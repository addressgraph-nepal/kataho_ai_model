#!/usr/bin/env python3
"""STEP 1: build the compressed base model (any PC, no GPU needed).

Already done: the result, models/kataho-base, is in git. Everyone trains from
that same file. Only re-run this to change the model size, then push again.

  .venv/bin/python steps/step1_make_base_model.py --keep-layers 16 --keep-top 12288

From SmolLM2-135M-Instruct (Apache-2.0, 30 layers, 49,152 word pieces):
1. Vocabulary: keep the --keep-top most common pieces plus every piece the
   Kataho data uses (the rest of English still works from smaller pieces).
2. Layers: keep the --keep-layers layers that change the text the most
   (ShortGPT "block influence"), measured on English chats and Kataho answers.
3. Chat template: plain ChatML, with no built-in "SmolLM" system prompt.

Removing layers damages the model; steps 3a-3c repair it. The printed losses
show how much (lower is better).
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, AutoTokenizer

import kataho_common as kc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--keep-layers", type=int, default=16)
    parser.add_argument("--keep-top", type=int, default=12288,
                        help="Keep the N most common word pieces")
    parser.add_argument("--output-dir", type=Path,
                        default=kc.BASE_DIR)
    parser.add_argument("--force", action="store_true", help="Replace an existing output")
    return parser.parse_args()


def data_texts() -> list[list[dict[str, str]]]:
    """Every Kataho text, as chats, so their word pieces are kept."""
    chats = []
    for entry in kc.load_yaml("knowledge.yaml"):
        for q in entry["questions"]:
            chats.append([{"role": "system", "content": kc.SYSTEM_PROMPT},
                          {"role": "user", "content": q},
                          {"role": "assistant", "content": entry["answer"]}])
    for entry in kc.load_yaml("conversation.yaml"):
        for q in entry["questions"]:
            for a in entry["answers"]:
                chats.append([{"role": "user", "content": q}, {"role": "assistant", "content": a}])
    for screen in kc.load_yaml("app_screens.yaml"):
        for p in screen["phrases"]:
            chats.append([{"role": "user", "content": p},
                          {"role": "assistant", "content": f"Opening {screen['name']}. "
                           f'<action>{{"type": "navigate", "route": "{screen["route"]}"}}</action>'}])
    return chats


def trim_vocabulary(tokenizer, model, chats, keep_top):
    spec = json.loads(tokenizer.backend_tokenizer.to_str())
    bpe = spec["model"]
    vocab = bpe["vocab"]
    id_to_token = {i: t for t, i in vocab.items()}
    merges = [tuple(m.split(" ")) if isinstance(m, str) else tuple(m) for m in bpe["merges"]]
    made_by = {}
    for left, right in merges:
        made_by.setdefault(left + right, (left, right))
    used = set()
    for chat in chats:
        used.update(tokenizer.apply_chat_template(chat, tokenize=True)["input_ids"])
    special = {t["id"] for t in spec["added_tokens"]}
    alphabet = {i for t, i in vocab.items() if t not in made_by} - special
    keep = special | alphabet | set(range(keep_top)) | used
    stack = list(keep)
    while stack:  # every piece a kept piece is built from must stay too
        for part in made_by.get(id_to_token.get(stack.pop()), ()):
            if vocab[part] not in keep:
                keep.add(vocab[part])
                stack.append(vocab[part])
    keep_ids = sorted(keep)
    old_to_new = {old: new for new, old in enumerate(keep_ids)}
    kept_tokens = {id_to_token[i] for i in keep_ids}
    bpe["vocab"] = {id_to_token[i]: old_to_new[i] for i in keep_ids}
    bpe["merges"] = [f"{l} {r}" for l, r in merges
                     if l in kept_tokens and r in kept_tokens and l + r in kept_tokens]
    for token in spec["added_tokens"]:
        token["id"] = old_to_new[token["id"]]
    # transformers drops SmolLM2's "split digits" rule when it re-saves the
    # tokenizer; llama.cpp needs it to recognise the tokenizer. Restore it.
    from huggingface_hub import hf_hub_download

    original = json.loads(Path(hf_hub_download(kc.SOURCE_MODEL, "tokenizer.json")).read_text())
    spec["pre_tokenizer"] = original["pre_tokenizer"]
    new_tokenizer = AutoTokenizer.from_pretrained(kc.SOURCE_MODEL)
    new_tokenizer._tokenizer = Tokenizer.from_str(json.dumps(spec))
    new_tokenizer.chat_template = kc.CHAT_TEMPLATE

    # Checks: Kataho text tokenizes the same; other text still round-trips.
    tokenizer.chat_template = kc.CHAT_TEMPLATE
    for chat in chats:
        old = tokenizer.apply_chat_template(chat, tokenize=True)["input_ids"]
        new = new_tokenizer.apply_chat_template(chat, tokenize=True)["input_ids"]
        if new != [old_to_new[i] for i in old]:
            raise AssertionError(f"tokenizes differently: {chat[1]['content']!r}")
    if new_tokenizer.tokenize("0222") != ["0", "2", "2", "2"]:
        raise AssertionError("digits must be split one by one, as llama.cpp does")
    for text in ["Hello! Can you open my wallet? 😀 #42 — café", "मेरो कोड ०९ नक्सा",
                 "\t spaces,\nnew lines & symbols {}[]<>/\\|", "Photosynthesis in Kathmandu"]:
        if new_tokenizer.decode(new_tokenizer(text)["input_ids"]) != text:
            raise AssertionError(f"round-trip failed: {text!r}")

    old_embedding = model.get_input_embeddings().weight.detach().clone()
    model.resize_token_embeddings(len(keep_ids))
    with torch.no_grad():
        model.get_input_embeddings().weight.copy_(old_embedding[keep_ids])
    model.tie_weights()
    model.config.vocab_size = len(keep_ids)
    for name in ("bos_token_id", "eos_token_id", "pad_token_id"):
        value = getattr(model.config, name, None)
        if value is not None:
            setattr(model.config, name, old_to_new[value])
            if model.generation_config is not None:
                setattr(model.generation_config, name, old_to_new[value])
    print(f"Vocabulary: {len(vocab):,} -> {len(keep_ids):,} pieces "
          f"(Kataho data uses {len(used):,})", flush=True)
    return new_tokenizer, keep_ids


def assistant_loss(model, examples) -> float:
    total = count = 0
    with torch.inference_mode():
        for ex in examples:
            labels = torch.tensor([ex["labels"]])
            n = int((labels[:, 1:] != -100).sum())
            total += float(model(input_ids=torch.tensor([ex["input_ids"]]), labels=labels).loss) * n
            count += n
    return total / count


def main() -> None:
    args = parse_args()
    out = args.output_dir
    if out.exists() and any(out.iterdir()):
        if not args.force:
            raise SystemExit(f"{out} exists. Add --force to replace it.")
        shutil.rmtree(out)
    torch.manual_seed(0)
    tokenizer = AutoTokenizer.from_pretrained(kc.SOURCE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(kc.SOURCE_MODEL, dtype=torch.float32).eval()
    chats = data_texts()
    tokenizer, keep_ids = trim_vocabulary(tokenizer, model, chats, args.keep_top)

    # Examples to score layers with: English chats and Kataho answers.
    english = [e for e in (kc.encode(tokenizer, m[:2], 512)
                           for m in kc.smoltalk_chats("test", limit=200)) if e][:60]
    kataho = [e for e in (kc.encode(tokenizer, c, 512) for c in chats[::7]) if e][:60]
    examples = english + kataho
    layers = model.model.layers
    total = len(layers)
    influence = torch.zeros(total, dtype=torch.float64)
    tokens = 0
    with torch.inference_mode():
        for ex in examples:
            hidden = model(input_ids=torch.tensor([ex["input_ids"]]),
                           output_hidden_states=True).hidden_states
            for i in range(total):
                influence[i] += (1 - torch.nn.functional.cosine_similarity(
                    hidden[i][0], hidden[i + 1][0], dim=-1)).sum().double()
            tokens += len(ex["input_ids"])
    influence /= tokens
    removable = sorted(range(1, total - 1), key=lambda i: float(influence[i]))
    drop = set(removable[: total - args.keep_layers])
    kept = [i for i in range(total) if i not in drop]

    before = (assistant_loss(model, english), assistant_loss(model, kataho))
    model.model.layers = torch.nn.ModuleList(layers[i] for i in kept)
    for i, layer in enumerate(model.model.layers):
        layer.self_attn.layer_idx = i
    model.config.num_hidden_layers = len(kept)
    if getattr(model.config, "layer_types", None):
        model.config.layer_types = [model.config.layer_types[i] for i in kept]
    after = (assistant_loss(model, english), assistant_loss(model, kataho))
    params = sum(p.numel() for p in model.parameters())
    print(f"Layers: {total} -> {len(kept)} (kept {kept})")
    print(f"Parameters: {params / 1e6:.1f}M")
    print(f"Loss on English chat:     {before[0]:.3f} -> {after[0]:.3f}")
    print(f"Loss on Kataho answers:   {before[1]:.3f} -> {after[1]:.3f}")

    out.mkdir(parents=True, exist_ok=True)
    model.to(torch.bfloat16).save_pretrained(out, max_shard_size="45MB")
    tokenizer.save_pretrained(out)
    (out / "base_info.json").write_text(json.dumps({
        "source_model": kc.SOURCE_MODEL, "license": "Apache-2.0",
        "keep_layers": args.keep_layers, "kept_layers": kept, "keep_top": args.keep_top,
        "parameters": params, "vocab_size": len(keep_ids),
        "loss_english_chat": {"before": before[0], "after": after[0]},
        "loss_kataho": {"before": before[1], "after": after[1]},
        "influence": [round(float(x), 6) for x in influence],
        "kept_old_ids": keep_ids,
    }) + "\n", encoding="utf-8")
    print(f"Saved: {out}\nNext: step 2 (make the data).")


if __name__ == "__main__":
    main()
