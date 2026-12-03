#!/usr/bin/env python3
"""Score a model on the held-out Kataho test rows.

Generates a reply for each test question (greedy, like the app should) and
checks the <action> JSON and the spoken reply against the expected ones.
Works on a Hugging Face model folder (--model) or on a GGUF file (--gguf, run
with llama.cpp's llama-completion, which is what the app runs).

The test rows come from the same generator as the training rows, so scores
are an upper bound; also try questions written by real users.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import kataho_data

ROOT = Path(__file__).parent
COMPLETION = ROOT / "llama.cpp/build/bin/llama-completion"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", type=Path, help="Hugging Face model folder")
    source.add_argument("--gguf", type=Path, help="GGUF file")
    parser.add_argument("--tokenizer", type=Path, help="Tokenizer folder (default: --model, "
                        "or models/smollm2-nepali for --gguf)")
    parser.add_argument("--split", default="test", choices=["test", "val"])
    parser.add_argument("--cap-per-target", type=int, default=10)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=360)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4, help="Parallel llama.cpp runs")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--report", type=Path, help="Write detailed results as JSON")
    return parser.parse_args()


def generate_hf(args, tokenizer, prompts):
    import torch
    from transformers import AutoModelForCausalLM

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(device).eval()
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    replies = []
    for start in range(0, len(prompts), args.batch_size):
        batch = tokenizer(prompts[start : start + args.batch_size], return_tensors="pt",
                          padding=True, add_special_tokens=False).to(device)
        with torch.inference_mode():
            output = model.generate(**batch, max_new_tokens=args.max_new_tokens, do_sample=False,
                                    pad_token_id=tokenizer.pad_token_id)
        replies += tokenizer.batch_decode(output[:, batch["input_ids"].shape[1] :],
                                          skip_special_tokens=True)
        print(f"  generated {len(replies)}/{len(prompts)}", flush=True)
    return replies


def generate_gguf(args, prompts):
    if not COMPLETION.exists():
        raise FileNotFoundError(f"{COMPLETION} not found; build llama.cpp (see export.py --help)")

    def run(prompt):
        result = subprocess.run(
            [str(COMPLETION), "-m", str(args.gguf), "-p", prompt, "-n", str(args.max_new_tokens),
             "--temp", "0", "-no-cnv", "--no-display-prompt", "--no-warmup", "-t", "3"],
            capture_output=True, text=True, errors="replace", check=True,
        )
        return result.stdout.split("<|im_end|>")[0].rstrip().removesuffix("[end of text]").rstrip()

    replies = []
    with ThreadPoolExecutor(args.workers) as pool:
        for reply in pool.map(run, prompts):
            replies.append(reply)
            if len(replies) % 50 == 0:
                print(f"  generated {len(replies)}/{len(prompts)}", flush=True)
    return replies


def main() -> None:
    args = parse_args()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer or args.model or ROOT / "models/smollm2-nepali"
    )
    rows = kataho_data.load_split(args.split, cap=args.cap_per_target)
    rows.sort(key=lambda row: row["id"])
    if args.limit:
        rows = rows[: args.limit]
    prompts = [tokenizer.apply_chat_template(row["messages"][:2], tokenize=False,
                                             add_generation_prompt=True) for row in rows]
    print(f"Evaluating {len(rows)} {args.split} rows with {args.model or args.gguf}", flush=True)
    replies = generate_hf(args, tokenizer, prompts) if args.model else generate_gguf(args, prompts)

    totals = defaultdict(lambda: defaultdict(int))
    results = []
    for row, reply in zip(rows, replies):
        want_text, want_action = kataho_data.parse_reply(row["messages"][2]["content"])
        got_text, got_action = kataho_data.parse_reply(reply)
        checks = {
            "action_valid": got_action not in (None, "INVALID"),
            "action_correct": got_action == want_action,
            "reply_correct": got_text == want_text,
        }
        checks["all_correct"] = checks["action_correct"] and checks["reply_correct"]
        for group in ("all", f"intent:{row['intent']}", f"lang:{row['lang']}"):
            totals[group]["rows"] += 1
            for name, ok in checks.items():
                totals[group][name] += ok
        results.append({"id": row["id"], "intent": row["intent"], "lang": row["lang"],
                        "question": row["messages"][1]["content"],
                        "expected": row["messages"][2]["content"], "got": reply.strip(), **checks})

    print(f"\n{'group':34s} {'rows':>5s} {'action ok':>10s} {'reply ok':>9s} {'both':>7s} {'valid':>7s}")
    for group in sorted(totals, key=lambda g: (g != "all", g)):
        t = totals[group]
        pct = lambda key: f"{100 * t[key] / t['rows']:.1f}%"
        print(f"{group:34s} {t['rows']:5d} {pct('action_correct'):>10s} {pct('reply_correct'):>9s} "
              f"{pct('all_correct'):>7s} {pct('action_valid'):>7s}")

    failures = [r for r in results if not r["all_correct"]]
    for failure in failures[:5]:
        print(f"\nFAIL {failure['id']} [{failure['intent']}] {failure['question']!r}\n"
              f"  expected: {failure['expected']!r}\n  got:      {failure['got']!r}")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps({"summary": totals, "results": results},
                                          ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\nReport: {args.report}")


if __name__ == "__main__":
    main()
