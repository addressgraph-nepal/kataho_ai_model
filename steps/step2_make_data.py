#!/usr/bin/env python3
"""STEP 2: build and check the Kataho training data (any PC, seconds).

  .venv/bin/python steps/step2_make_data.py

Reads the files you edit, data/knowledge.yaml, data/app_screens.yaml and
data/conversation.yaml, checks them, and writes data/built/train.jsonl,
val.jsonl and test.jsonl. Run it after every change to the data, and commit
data/built so the GPU PC trains on exactly the same rows.

Quality rules (the build stops with an ERROR if one fails):
- every text is filled in; every entry has at least 5 questions (screens 6)
- no question appears twice, in the same or in different entries
- knowledge answers are 1 to 4 sentences
- with --tokenizer: every chat fits in --max-length tokens

Split: for every entry, one question goes to test and one to validation; the
model never trains on them. So the test asks known facts in new words, which
is how real users ask.

Training rows also get:
- a lower-case, no-punctuation copy of some questions (people type like that)
- short multi-turn chats made from training rows (the app keeps the history)
- Kataho code and search requests (codes and places are random examples)
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import kataho_common as kc

SEED = 1234
CODE_WORDS = ["Laksha", "Niwas", "Album", "Angle", "Lakshya", "Kantha", "Sundar", "Basti",
              "Shanti", "Pragati", "Kamal", "Nagar", "Tole", "Marga", "Chowk", "Pokhari"]
PLACES = ["Lazimpat", "Thamel", "Baneshwor", "Patan Durbar Square", "Boudhanath", "Kalanki",
          "Koteshwor", "Lakeside Pokhara", "Bhaktapur", "Chabahil", "Maharajgunj",
          "Jawalakhel", "Butwal", "Biratnagar", "Dharan", "Chitwan", "Janakpur", "Kirtipur"]
PLATES = ["Ram Niwas", "Hari Niwas", "Sundar Basti", "Shanti Kunja", "Laxmi Sadan", "Gita Bhawan"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokenizer", type=Path, default=kc.BASE_DIR)
    parser.add_argument("--max-length", type=int, default=768)
    parser.add_argument("--multi-turn", type=int, default=300, help="Multi-turn chats to add")
    parser.add_argument("--code-requests", type=int, default=60)
    return parser.parse_args()


def norm(text: str) -> str:
    return re.sub(r"[\s?.!,]+", " ", text.lower()).strip()


def sentences(text: str) -> int:
    return len([s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z\"(])", text.strip()) if s])


def chat(question: str, answer: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": kc.SYSTEM_PROMPT},
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer}]


def with_action(text: str, action: dict) -> str:
    return f"{text}\n<action>{json.dumps(action, ensure_ascii=False)}</action>"


class Checker:
    def __init__(self):
        self.errors: list[str] = []
        self.seen: dict[str, str] = {}

    def error(self, message: str) -> None:
        self.errors.append(message)

    def text(self, value, where: str) -> None:
        if not isinstance(value, str) or not value.strip():
            self.error(f"{where}: empty or missing text")

    def questions(self, items, minimum: int, where: str) -> None:
        if not isinstance(items, list) or len(items) < minimum:
            self.error(f"{where}: needs at least {minimum} questions, has "
                       f"{len(items) if isinstance(items, list) else 0}")
            return
        for q in items:
            self.text(q, where)
            key = norm(q)
            if key in self.seen:
                self.error(f"{where}: question {q!r} is also in {self.seen[key]}")
            self.seen[key] = where


def split_questions(questions: list[str], rng: random.Random, held: int = 2):
    """(train, val, test): one question each for val and test."""
    order = list(questions)
    rng.shuffle(order)
    if len(order) < 3:
        return order, [], []
    if held == 1:
        return order[1:], [], order[:1]
    return order[2:], order[1:2], order[:1]


def main() -> None:
    args = parse_args()
    rng = random.Random(SEED)
    check = Checker()
    knowledge = kc.load_yaml("knowledge.yaml")
    screens = kc.load_yaml("app_screens.yaml")
    conversation = kc.load_yaml("conversation.yaml")

    # ── checks ──
    ids = Counter(e.get("id") for e in knowledge + conversation)
    for name, count in ids.items():
        if count > 1:
            check.error(f"id {name!r} is used {count} times")
    for e in knowledge:
        where = f"knowledge.yaml {e.get('id')}"
        check.text(e.get("answer"), where)
        check.questions(e.get("questions"), 5, where)
        if e.get("source") not in ("app", "website"):
            check.error(f"{where}: source must be app or website")
        if isinstance(e.get("answer"), str) and not 1 <= sentences(e["answer"]) <= 4:
            check.error(f"{where}: answer has {sentences(e['answer'])} sentences (1 to 4)")
    for s in screens:
        where = f"app_screens.yaml {s.get('route')}"
        check.text(s.get("route"), where)
        check.text(s.get("name"), where)
        check.questions(s.get("phrases"), 6, where)
    for e in conversation:
        where = f"conversation.yaml {e.get('id')}"
        check.questions(e.get("questions"), 5, where)
        if not e.get("answers"):
            check.error(f"{where}: needs answers")
        for a in e.get("answers") or []:
            check.text(a, where)
    if check.errors:
        print("ERRORS in the data files:")
        for message in check.errors:
            print(f"  - {message}")
        sys.exit(1)

    # ── rows ──
    split = {"train": [], "val": [], "test": []}

    def add(name, kind, topic, messages):
        split[name].append({"id": f"{name}-{len(split[name]) + 1:04d}", "kind": kind,
                            "topic": topic, "messages": messages})

    for e in knowledge:
        for name, qs in zip(("train", "val", "test"), split_questions(e["questions"], rng)):
            for q in qs:
                add(name, "knowledge", e["id"], chat(q, e["answer"]))
    for s in screens:
        reply = with_action(f"Opening {s['name']}.", {"type": "navigate", "route": s["route"]})
        for name, qs in zip(("train", "val", "test"), split_questions(s["phrases"], rng)):
            for q in qs:
                add(name, "screen", s["route"], chat(q, reply))
    for e in conversation:
        for name, qs in zip(("train", "val", "test"),
                            split_questions(e["questions"], rng, held=2 if len(e["questions"]) >= 7 else 1)):
            for i, q in enumerate(qs):
                add(name, "conversation", e["id"], chat(q, e["answers"][i % len(e["answers"])]))

    # Kataho codes and searches: values are random examples of the formats.
    def code():
        w1, w2 = rng.sample(CODE_WORDS, 2)
        return f"{rng.randint(1, 14):02d} {w1} {w2} {rng.randint(0, 7999):04d}"
    code_templates = ["show {c} on the map", "where is {c}", "find {c}", "take me to {c}",
                      "{c}", "locate kataho code {c}", "open {c}", "navigate to {c}",
                      "what place is {c}", "search {c}", "how do I get to {c}"]
    search_kinds = [
        ("plus_code", lambda: "7MV" + "".join(rng.choice("23456789CFGHJMPQRVWX") for _ in range(5))
         + "+" + "".join(rng.choice("23456789CFGHJMPQRVWX") for _ in range(3)),
         ["find plus code {v}", "search {v}", "where is {v}", "{v}"]),
        ("lat_lng", lambda: f"{rng.uniform(26.4, 30.4):.8f},{rng.uniform(80.1, 88.2):.8f}",
         ["show {v}", "find location {v}", "what is the kataho code of {v}", "{v}"]),
        ("kid", lambda: f"{rng.randint(1, 14):02d}-{rng.randint(1, 400):03d}-"
                        f"{rng.randint(1, 400):03d}-{rng.randint(0, 7999):04d}",
         ["find KID {v}", "search kataho id {v}", "where is KID {v}", "{v}"]),
        ("location", lambda: rng.choice(PLACES),
         ["search {v}", "find {v}", "where is {v}", "show {v} on the map"]),
        ("plate", lambda: rng.choice(PLATES),
         ["find plate {v}", "search plate {v}", "where is the {v} plate"]),
    ]
    for i in range(args.code_requests):
        name = "test" if i % 10 == 0 else "val" if i % 10 == 1 else "train"
        c = code()
        reply = with_action(f"Showing {c} on the map.",
                            {"type": "navigate_kataho_code", "route": "tab:map", "code": c})
        add(name, "code", "kataho_code_lookup", chat(rng.choice(code_templates).format(c=c), reply))
        kind, value, templates = search_kinds[i % len(search_kinds)]
        v = value()
        reply = with_action(f"Searching for {v}.", {"type": "search", "route": "/search",
                                                    "query_type": kind, "query": v})
        add(name, "search", f"search_{kind}", chat(rng.choice(templates).format(v=v), reply))

    # Typing variants: lower case, no punctuation, for some training questions.
    for row in list(split["train"]):
        q = row["messages"][1]["content"]
        casual = re.sub(r"[?.!,]", "", q.lower()).strip()
        if casual and casual != q and row["kind"] in ("knowledge", "screen") and rng.random() < 0.4:
            add("train", row["kind"], row["topic"], chat(casual, row["messages"][2]["content"]))

    # Multi-turn chats from training rows: greeting -> question(s) -> thanks.
    singles = [r for r in split["train"] if r["kind"] in ("knowledge", "screen", "code")]
    openers = [r for r in split["train"] if r["topic"] in ("greeting", "how_are_you")]
    closers = [r for r in split["train"] if r["topic"] in ("thanks", "goodbye")]
    for _ in range(args.multi_turn):
        parts = rng.sample(singles, rng.choice([1, 2, 2, 3]))
        if rng.random() < 0.4:
            parts.insert(0, rng.choice(openers))
        if rng.random() < 0.5:
            parts.append(rng.choice(closers))
        if len(parts) < 2:
            parts.append(rng.choice(singles))
        messages = [{"role": "system", "content": kc.SYSTEM_PROMPT}]
        for part in parts:
            messages += part["messages"][1:]
        add("train", "multi_turn", "+".join(p["topic"] for p in parts), messages)

    # Never test on something trained on.
    trained = {norm(r["messages"][1]["content"]) for r in split["train"]}
    for name in ("val", "test"):
        leaked = [r for r in split[name] if norm(r["messages"][1]["content"]) in trained]
        if leaked:
            print(f"ERROR: {len(leaked)} {name} questions are also in training, "
                  f"e.g. {leaked[0]['messages'][1]['content']!r}")
            sys.exit(1)

    if args.tokenizer and (args.tokenizer / "tokenizer.json").exists():
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
        lengths = []
        for name, rows in split.items():
            for row in rows:
                encoded = kc.encode(tokenizer, row["messages"], args.max_length)
                if encoded is None:
                    print(f"ERROR: {row['id']} is longer than {args.max_length} tokens")
                    sys.exit(1)
                lengths.append(len(encoded["input_ids"]))
        print(f"Tokens per chat: median {sorted(lengths)[len(lengths) // 2]}, max {max(lengths)}")

    for rows in split.values():
        rng.shuffle(rows)
    for name, rows in split.items():
        kc.write_jsonl(kc.BUILT_DIR / f"{name}.jsonl", rows)
    print(f"Facts: {len(knowledge)} knowledge topics, {len(screens)} screens, "
          f"{len(conversation)} conversation topics")
    for name, rows in split.items():
        kinds = Counter(r["kind"] for r in rows)
        print(f"{name:5s} {len(rows):5d} rows: " + ", ".join(f"{k} {v}" for k, v in kinds.most_common()))
    print(f"Written to {kc.BUILT_DIR}. Next: step 3a (on the GPU PC).")


if __name__ == "__main__":
    main()
