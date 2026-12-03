#!/usr/bin/env python3
"""STEP 4: test a model. Run it after EVERY stage of step 3, and on the GGUF
from step 5. Any PC (a GPU makes it faster).

  .venv/bin/python steps/step4_test.py --model outputs/3a-repair/best           # after 3a and 3b
  .venv/bin/python steps/step4_test.py --model outputs/3c-kataho/best --kataho  # after 3c
  .venv/bin/python steps/step4_test.py --gguf outputs/gguf/kataho-Q4_K_M.gguf --kataho
  .venv/bin/python steps/step4_test.py --model outputs/3c-kataho/best --ask     # type questions

Without --kataho: asks a few general English questions. After 3a the answers
may be odd but must be real English sentences; after 3b they must be sensible
answers.

With --kataho: asks every question in data/built/test.jsonl. The model never
trained on these exact questions, so this shows whether it learned the facts
or only memorised sentences.
- screens, codes, searches: the <action> must be exactly right
- knowledge and conversation: the answer must contain most of the expected
  words (word overlap, F1 >= 0.6)
"""

from __future__ import annotations

import argparse
import re
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import kataho_common as kc

COMPLETION = kc.ROOT / "llama.cpp/build/bin/llama-completion"
GENERAL = [
    "Hi! How are you today?",
    "What is the capital of France?",
    "Give me three tips to sleep better.",
    "Explain what a map is to a child in two sentences.",
    "Write one sentence about the mountains of Nepal.",
    "What is 12 plus 7?",
]
CONVERSATION = ["hello", "what is a kataho code?", "how do I share it with a friend?", "thanks!"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", type=Path, help="Model folder from step 3")
    source.add_argument("--gguf", type=Path, help="GGUF file from step 5")
    parser.add_argument("--kataho", action="store_true", help="Score the Kataho test questions")
    parser.add_argument("--ask", action="store_true", help="Type your own questions")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


class Generator:
    def __init__(self, args):
        from transformers import AutoTokenizer

        self.args = args
        self.tokenizer = AutoTokenizer.from_pretrained(args.model or kc.BASE_DIR)
        if args.model:
            import torch
            from transformers import AutoModelForCausalLM

            self.device = ("cuda" if torch.cuda.is_available() else "cpu") \
                if args.device == "auto" else args.device
            self.model = AutoModelForCausalLM.from_pretrained(args.model).to(self.device).eval()
            self.tokenizer.padding_side = "left"
        elif not COMPLETION.exists():
            raise SystemExit(f"{COMPLETION} not found: build llama.cpp (see README step 5)")

    def __call__(self, chats: list[list[dict]]) -> list[str]:
        prompts = [self.tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=True)
                   for c in chats]
        return self._hf(prompts) if self.args.model else self._gguf(prompts)

    def _hf(self, prompts):
        import torch

        out = []
        pad = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None \
            else self.tokenizer.eos_token_id
        for start in range(0, len(prompts), self.args.batch_size):
            batch = self.tokenizer(prompts[start : start + self.args.batch_size], return_tensors="pt",
                                   padding=True, add_special_tokens=False).to(self.device)
            with torch.inference_mode():
                ids = self.model.generate(**batch, max_new_tokens=self.args.max_new_tokens,
                                          do_sample=False, pad_token_id=pad,
                                          eos_token_id=self.tokenizer.convert_tokens_to_ids("<|im_end|>"))
            out += self.tokenizer.batch_decode(ids[:, batch["input_ids"].shape[1]:],
                                               skip_special_tokens=True)
        return [o.strip() for o in out]

    def _gguf(self, prompts):
        def run(prompt):
            result = subprocess.run(
                [str(COMPLETION), "-m", str(self.args.gguf), "-p", prompt,
                 "-n", str(self.args.max_new_tokens), "--temp", "0", "--repeat-penalty", "1.0",
                 "-no-cnv", "--no-display-prompt", "--no-warmup", "-t", "3"],
                capture_output=True, text=True, errors="replace", check=True)
            return result.stdout.split("<|im_end|>")[0].removesuffix("[end of text]").strip()

        with ThreadPoolExecutor(4) as pool:
            return list(pool.map(run, prompts))


def words(text: str) -> Counter:
    return Counter(re.findall(r"[a-z0-9]+", text.lower()))


def f1(got: str, want: str) -> float:
    g, w = words(got), words(want)
    same = sum((g & w).values())
    if not same:
        return 0.0
    precision, recall = same / sum(g.values()), same / sum(w.values())
    return 2 * precision * recall / (precision + recall)


def main() -> None:
    args = parse_args()
    generate = Generator(args)
    system = [{"role": "system", "content": kc.SYSTEM_PROMPT}]

    if args.ask:
        history = list(system)
        print("Type a question (empty line to quit, 'reset' to clear the chat).")
        while True:
            question = input("\nyou> ").strip()
            if not question:
                return
            if question == "reset":
                history = list(system)
                continue
            history.append({"role": "user", "content": question})
            reply = generate([history])[0]
            history.append({"role": "assistant", "content": reply})
            print(f"bot> {reply}")

    if not args.kataho:
        for question, reply in zip(GENERAL, generate([[{"role": "user", "content": q}] for q in GENERAL])):
            print(f"\nQ: {question}\nA: {reply}")
        print("\nPass: every answer is real English. After 3b: every answer is also sensible. "
              "Nonsense or one word repeated means the stage failed (README, 'If a stage fails').")
        return

    rows = kc.read_jsonl(kc.BUILT_DIR / "test.jsonl")
    replies = generate([r["messages"][:-1] for r in rows])
    score = defaultdict(lambda: [0, 0])
    failures = []
    for row, reply in zip(rows, replies):
        want_text, want_action = kc.parse_reply(row["messages"][-1]["content"])
        got_text, got_action = kc.parse_reply(reply)
        if want_action is not None:
            ok = got_action == want_action
        else:
            ok = got_action is None and f1(got_text, want_text) >= 0.6
        score[row["kind"]][0] += ok
        score[row["kind"]][1] += 1
        if not ok:
            failures.append((row, reply))
    total = [sum(v[0] for v in score.values()), sum(v[1] for v in score.values())]
    print(f"\n{'kind':14s} {'passed':>12s}")
    for kind, (ok, n) in sorted(score.items()):
        print(f"{kind:14s} {ok:4d}/{n:<4d} {100 * ok / n:5.1f}%")
    print(f"{'ALL':14s} {total[0]:4d}/{total[1]:<4d} {100 * total[0] / total[1]:5.1f}%")
    for row, reply in failures[:8]:
        print(f"\nFAIL [{row['kind']}/{row['topic']}] {row['messages'][-2]['content']!r}"
              f"\n  want: {row['messages'][-1]['content']!r}\n  got:  {reply!r}")

    chat = list(system)
    print("\nA short conversation (the app keeps chat history):")
    for question in CONVERSATION:
        chat.append({"role": "user", "content": question})
        reply = generate([chat])[0]
        chat.append({"role": "assistant", "content": reply})
        print(f"  you> {question}\n  bot> {reply}")
    print("\nPass: ALL at least 80%, screens/codes/searches at least 95%, and the conversation "
          "makes sense. Below that, see README 'If a stage fails'.")


if __name__ == "__main__":
    main()
