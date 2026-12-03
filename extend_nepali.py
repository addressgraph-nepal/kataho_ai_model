#!/usr/bin/env python3
"""Give the trimmed model a tokenizer that handles Nepali well.

SmolLM2's word-splitting rule treats Nepali vowel signs (ा ि ी ु ...) as
non-letters, so every Nepali word is cut apart at each vowel sign before word
pieces apply, and Nepali costs ~5x more pieces than English. This script:

1. Switches the splitting rule to llama.cpp's "qwen35" rule: the same idea as
   SmolLM's (single digits, words with a leading space) but vowel signs stay
   inside words. llama.cpp and the app's llamadart runtime both support it.
2. Removes the old pieces that were fragments of Nepali bytes.
3. Learns new Nepali pieces from Nepali text (FineWeb-2 npi_Deva, ODC-By) and
   appends them. English pieces and merges are kept unchanged.
4. Starts each new piece's embedding at the average of the old pieces that
   spelled it, so training begins from a sensible point.
"""

from __future__ import annotations

import argparse
import json
from itertools import islice
from pathlib import Path

import torch
from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from transformers import AutoModelForCausalLM, AutoTokenizer

import kataho_data

ROOT = Path(__file__).parent
# llama.cpp src/llama-vocab.cpp, LLAMA_VOCAB_PRE_TYPE_QWEN35 (original form).
QWEN35_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
PRE_TOKENIZER = {
    "type": "Sequence",
    "pretokenizers": [
        {"type": "Split", "pattern": {"Regex": QWEN35_PATTERN},
         "behavior": "Isolated", "invert": False},
        {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False,
         "use_regex": False},
    ],
}
BYTE_TO_CHAR = pre_tokenizers.ByteLevel.alphabet()
CHECK_TEXTS = [
    "Hello! Can you open my wallet? 😀 #42 — café",
    "malai najik ko hospital dekhau na please",
    "मेरो काठो कोड १२ ००१ ००२ ०१२३ नक्सामा देखाउनुस्",
    "ठीक छ, तपाईंलाई प्रोफाइल सम्पादनमा लैजाँदैछु।",
    "What's the weather in Kathmandu tomorrow?\n\n  it's    fine\t\tok",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "outputs/smollm2-trimmed")
    parser.add_argument("--nepali-text", type=Path,
                        default=ROOT / "outputs/nepali/fineweb2_npi_sample.txt",
                        help="One document per line (see fetch_nepali.py)")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "models/smollm2-nepali")
    parser.add_argument("--new-tokens", type=int, default=8000)
    parser.add_argument("--train-lines", type=int, default=30000,
                        help="Nepali documents used to learn the new pieces")
    return parser.parse_args()


def _bytes_to_unicode() -> list[str]:
    """GPT-2's byte -> printable character table, indexed by byte value."""
    printable = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + \
        list(range(ord("®"), ord("ÿ") + 1))
    chars = printable[:]
    extra = 0
    for byte in range(256):
        if byte not in printable:
            printable.append(byte)
            chars.append(256 + extra)
            extra += 1
    table = dict(zip(printable, chars))
    return [chr(table[byte]) for byte in range(256)]


CHAR_TO_BYTE = {char: byte for byte, char in enumerate(_bytes_to_unicode())}


def piece_bytes(piece: str) -> bytes:
    return bytes(CHAR_TO_BYTE[ch] for ch in piece)


def is_ascii_piece(piece: str) -> bool:
    return all(byte < 128 for byte in piece_bytes(piece))


def main() -> None:
    args = parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {args.output_dir}")

    old_tokenizer = AutoTokenizer.from_pretrained(args.model)
    spec = json.loads(old_tokenizer.backend_tokenizer.to_str())
    vocab: dict[str, int] = spec["model"]["vocab"]
    merges = [tuple(m.split(" ")) if isinstance(m, str) else tuple(m)
              for m in spec["model"]["merges"]]
    made_by = {left + right: (left, right) for left, right in merges}

    with args.nepali_text.open(encoding="utf-8") as text_file:
        nepali_lines = [line.strip() for line in islice(text_file, args.train_lines + 2000)]
    train_lines, held_out = nepali_lines[: args.train_lines], nepali_lines[args.train_lines :]

    # 1. Old non-ASCII merged pieces that Nepali text uses are Nepali byte
    #    fragments: remove them, and anything built from them.
    probe = Tokenizer.from_str(json.dumps({**spec, "pre_tokenizer": PRE_TOKENIZER}))
    touched = set()
    for line in train_lines[:3000]:
        touched.update(probe.encode(line).tokens)
    drop = {tok for tok in touched if tok in made_by and not is_ascii_piece(tok)}
    drop |= {tok for tok in vocab if tok in made_by and any(
        "ऀ" <= ch <= "ॿ" for ch in piece_bytes(tok).decode("utf-8", "ignore"))}
    changed = True
    while changed:
        changed = False
        for tok, (left, right) in made_by.items():
            if tok in vocab and tok not in drop and (left in drop or right in drop):
                drop.add(tok)
                changed = True
    kept = [tok for tok, _ in sorted(vocab.items(), key=lambda item: item[1]) if tok not in drop]
    kept_merges = [(l, r) for l, r in merges if l + r not in drop and l not in drop and r not in drop]
    print(f"Removed {len(drop)} old Nepali-fragment pieces; kept {len(kept)}", flush=True)

    # 2. Learn Nepali pieces with the new splitting rule.
    learner = Tokenizer(models.BPE())
    learner.pre_tokenizer = Tokenizer.from_str(
        json.dumps({**spec, "pre_tokenizer": PRE_TOKENIZER})).pre_tokenizer
    trainer = trainers.BpeTrainer(
        vocab_size=256 + int(args.new_tokens * 1.6), min_frequency=5,
        initial_alphabet=BYTE_TO_CHAR, show_progress=False,
    )
    learner.train_from_iterator(train_lines, trainer=trainer)
    learned = json.loads(learner.to_str())["model"]["merges"]
    learned = [tuple(m.split(" ")) if isinstance(m, str) else tuple(m) for m in learned]

    present = set(kept)
    new_tokens, new_merges = [], []
    for left, right in learned:
        token = left + right
        if token in present or is_ascii_piece(token):
            continue
        if left not in present or right not in present:
            continue
        present.add(token)
        new_tokens.append(token)
        new_merges.append((left, right))
        if len(new_tokens) == args.new_tokens:
            break
    print(f"Added {len(new_tokens)} Nepali pieces", flush=True)

    # 3. Assemble the tokenizer: old pieces keep their order (specials first),
    #    new pieces and their merges go last.
    final_vocab = kept + new_tokens
    old_to_new = {vocab[tok]: index for index, tok in enumerate(kept)}
    spec["pre_tokenizer"] = PRE_TOKENIZER
    spec["model"]["vocab"] = {tok: index for index, tok in enumerate(final_vocab)}
    spec["model"]["merges"] = [f"{l} {r}" for l, r in kept_merges + new_merges]
    for token in spec["added_tokens"]:
        token["id"] = old_to_new[token["id"]]
    new_tokenizer = AutoTokenizer.from_pretrained(args.model)
    new_tokenizer._tokenizer = Tokenizer.from_str(json.dumps(spec))

    for text in CHECK_TEXTS + held_out[:200]:
        ids = new_tokenizer(text, add_special_tokens=False)["input_ids"]
        if new_tokenizer.decode(ids) != text:
            raise AssertionError(f"Round-trip failed: {text[:80]!r}")
    print("Check passed: text encodes and decodes losslessly", flush=True)

    def pieces(tokenizer, texts):
        return sum(len(tokenizer(t, add_special_tokens=False)["input_ids"]) for t in texts)
    nepali_words = sum(len(t.split()) for t in held_out)
    rows = kataho_data.load_rows()
    replies = {lang: [r["messages"][2]["content"] for r in rows if r["lang"] == lang][:2000]
               for lang in ("en", "rom", "ne")}
    english_questions = [r["messages"][1]["content"] for r in rows if r["lang"] == "en"][:2000]
    stats = {
        "nepali_web_pieces_per_word": [pieces(old_tokenizer, held_out) / nepali_words,
                                       pieces(new_tokenizer, held_out) / nepali_words],
        "kataho_reply_pieces": {lang: [pieces(old_tokenizer, texts), pieces(new_tokenizer, texts)]
                                for lang, texts in replies.items()},
        "english_questions_pieces": [pieces(old_tokenizer, english_questions),
                                     pieces(new_tokenizer, english_questions)],
        "english_questions_unchanged": sum(
            old_tokenizer.tokenize(q) == new_tokenizer.tokenize(q) for q in english_questions
        ) / len(english_questions),
    }
    print(json.dumps(stats, indent=2), flush=True)

    # 4. Embeddings: copy kept rows; new rows = mean of the old pieces that
    #    spelled the same bytes.
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    old_embedding = model.get_input_embeddings().weight.detach().clone()
    old_bpe = old_tokenizer.backend_tokenizer.model
    rows_new = [old_embedding[vocab[tok]] for tok in kept]
    for token in new_tokens:
        ids = [t.id for t in old_bpe.tokenize(token)]
        rows_new.append(old_embedding[ids].mean(dim=0))
    model.resize_token_embeddings(len(final_vocab))
    with torch.no_grad():
        model.get_input_embeddings().weight.copy_(torch.stack(rows_new))
    model.tie_weights()
    model.config.vocab_size = len(final_vocab)
    for name in ("bos_token_id", "eos_token_id", "pad_token_id"):
        value = getattr(model.config, name, None)
        if value is not None:
            setattr(model.config, name, old_to_new[value])
            if model.generation_config is not None:
                setattr(model.generation_config, name, old_to_new[value])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.to(torch.bfloat16).save_pretrained(args.output_dir, max_shard_size="45MB")
    new_tokenizer.save_pretrained(args.output_dir)
    # transformers 5 rebuilds a "GPT2Tokenizer" from its own default splitting
    # rule and ignores the one in tokenizer.json; the generic class keeps it.
    config_path = args.output_dir / "tokenizer_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["tokenizer_class"] = "PreTrainedTokenizerFast"
    config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")
    reloaded = AutoTokenizer.from_pretrained(args.output_dir)
    for text in CHECK_TEXTS + held_out[:200]:
        if reloaded(text)["input_ids"] != new_tokenizer(text)["input_ids"]:
            raise AssertionError(f"Saved tokenizer splits differently: {text[:80]!r}")
    print("Check passed: saved tokenizer reloads with the same splitting", flush=True)
    (args.output_dir / "extend_info.json").write_text(json.dumps({
        "source_model": str(args.model), "pre_tokenizer": "qwen35",
        "removed_pieces": len(drop), "added_pieces": len(new_tokens),
        "vocab_size": len(final_vocab), "nepali_text": str(args.nepali_text),
        "train_lines": len(train_lines), "stats": stats,
        "parameters": sum(p.numel() for p in model.parameters()),
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Vocabulary {len(vocab)} -> {len(final_vocab)}; "
          f"parameters {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")
    print(f"Saved to {args.output_dir}")


if __name__ == "__main__":
    main()
