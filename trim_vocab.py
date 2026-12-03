#!/usr/bin/env python3
"""Shrink SmolLM2's vocabulary to the pieces Kataho needs.

Keeps the special tokens, the 256 byte-level base pieces (so any text can
still be encoded), the most common pieces of the original vocabulary, every
piece the training data uses, and every piece needed to build those. Removes
the rest from the tokenizer and from the tied embedding matrix.

The trimmed model must give the same results as the original on kept tokens;
the script checks this before it saves anything.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
ROOT = Path(__file__).parent
ROBUSTNESS_SAMPLES = [
    "Hello! Can you open my wallet? 😀 #42 — café",
    "malai najik ko hospital dekhau na please",
    "मेरो काठो कोड १२ ००१ ००२ ०१२३ नक्सामा देखाउनुस्",
    "What's the weather in Kathmandu tomorrow?",
    "\t  spaces,\nnew lines & symbols {}[]<>/\\|",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "kataho_chat.jsonl")
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/smollm2-trimmed"
    )
    parser.add_argument(
        "--keep-top",
        type=int,
        default=8192,
        help="Also keep the first N pieces of the original vocabulary (most common).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {args.output_dir}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    spec = json.loads(tokenizer.backend_tokenizer.to_str())
    bpe = spec["model"]
    if bpe["type"] != "BPE":
        raise ValueError("Expected a BPE tokenizer")
    vocab: dict[str, int] = bpe["vocab"]
    id_to_token = {index: token for token, index in vocab.items()}
    merges = [
        tuple(merge.split(" ")) if isinstance(merge, str) else tuple(merge)
        for merge in bpe["merges"]
    ]
    made_by = {}
    for left, right in merges:
        made_by.setdefault(left + right, (left, right))

    # 1. Pieces the training data uses (whole chat-formatted examples).
    examples = []
    used: set[int] = set()
    with args.data.open(encoding="utf-8") as data_file:
        for line in data_file:
            ids = tokenizer.apply_chat_template(
                json.loads(line)["messages"], tokenize=True
            )["input_ids"]
            examples.append(ids)
            used.update(ids)

    # 2. Specials, byte alphabet, most common pieces, used pieces.
    special_ids = {token["id"] for token in spec["added_tokens"]}
    alphabet_ids = {
        index for token, index in vocab.items() if token not in made_by
    } - special_ids
    keep = special_ids | alphabet_ids | set(range(args.keep_top)) | used

    # 3. Closure: every merge component of a kept piece must also be kept.
    stack = list(keep)
    while stack:
        token = id_to_token.get(stack.pop())
        for part in made_by.get(token, ()):
            part_id = vocab[part]
            if part_id not in keep:
                keep.add(part_id)
                stack.append(part_id)

    keep_ids = sorted(keep)
    old_to_new = {old: new for new, old in enumerate(keep_ids)}
    kept_tokens = {id_to_token[old] for old in keep_ids}
    print(
        f"Vocabulary: {len(vocab)} -> {len(keep_ids)} "
        f"(data uses {len(used)}, alphabet {len(alphabet_ids)}, "
        f"specials {len(special_ids)})",
        flush=True,
    )

    # 4. Build the trimmed tokenizer, keeping merge order.
    bpe["vocab"] = {id_to_token[old]: old_to_new[old] for old in keep_ids}
    bpe["merges"] = [
        f"{left} {right}"
        for left, right in merges
        if left in kept_tokens and right in kept_tokens and left + right in kept_tokens
    ]
    for token in spec["added_tokens"]:
        token["id"] = old_to_new[token["id"]]
    new_backend = Tokenizer.from_str(json.dumps(spec))
    new_tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    new_tokenizer._tokenizer = new_backend
    for name in ("bos_token", "eos_token", "pad_token", "unk_token"):
        value = getattr(new_tokenizer, name, None)
        if value is not None and new_tokenizer.convert_tokens_to_ids(value) is None:
            raise ValueError(f"{name} {value!r} was lost")

    # 5. Check: the data tokenizes to the same pieces, renumbered.
    with args.data.open(encoding="utf-8") as data_file:
        for line_number, (line, old_ids) in enumerate(
            zip(data_file, examples), start=1
        ):
            new_ids = new_tokenizer.apply_chat_template(
                json.loads(line)["messages"], tokenize=True
            )["input_ids"]
            if new_ids != [old_to_new[i] for i in old_ids]:
                raise AssertionError(f"Line {line_number} tokenizes differently")
    print("Check passed: all training examples tokenize identically", flush=True)

    # 6. Check: unseen text still round-trips (falls back to smaller pieces).
    for text in ROBUSTNESS_SAMPLES:
        ids = new_tokenizer(text)["input_ids"]
        if new_tokenizer.decode(ids) != text:
            raise AssertionError(f"Round-trip failed for {text!r}")
    print("Check passed: unseen text encodes and decodes losslessly", flush=True)

    # 7. Slice the tied embedding matrix.
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
    model.eval()
    before = sum(p.numel() for p in model.parameters())
    old_embedding = model.get_input_embeddings().weight.detach().clone()
    sample_old = torch.tensor([examples[0]])
    with torch.inference_mode():
        old_logits = model(sample_old).logits[0]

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
    after = sum(p.numel() for p in model.parameters())

    # 8. Check: same predictions, restricted to kept pieces.
    sample_new = torch.tensor([[old_to_new[i] for i in examples[0]]])
    with torch.inference_mode():
        new_logits = model(sample_new).logits[0]
    difference = (new_logits - old_logits[:, keep_ids]).abs().max().item()
    if difference > 1e-3:
        raise AssertionError(f"Logits differ by {difference}")
    print(f"Check passed: model outputs match (max difference {difference:.2e})")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.to(torch.bfloat16).save_pretrained(args.output_dir, max_shard_size="45MB")
    new_tokenizer.save_pretrained(args.output_dir)
    (args.output_dir / "trim_info.json").write_text(
        json.dumps(
            {
                "base_model": MODEL_ID,
                "vocab_before": len(vocab),
                "vocab_after": len(keep_ids),
                "keep_top": args.keep_top,
                "params_before": before,
                "params_after": after,
                "kept_old_ids": keep_ids,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Parameters: {before / 1e6:.1f}M -> {after / 1e6:.1f}M")
    print(f"Saved trimmed model to: {args.output_dir}")


if __name__ == "__main__":
    main()
