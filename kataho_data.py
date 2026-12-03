"""Shared data loading, splitting and tokenizing for the Kataho scripts.

Every script uses the same deterministic split, so the test rows are never
trained on, on any PC.

Split: rows are grouped by (intent, target), the command the row should
produce; targets with fewer than 3 rows are pooled per intent. Each group gives
5% of its rows to validation and 5% to test (at least one each when the group
has three or more rows), so rare commands appear in every split.

Balance: 98% of rows are navigation. Training caps each (intent, target) group
at --cap-per-target rows so rare intents (FAQ, code lookup, search, out of
scope) are not drowned out.
"""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).parent
CHAT_PATH = ROOT / "kataho_chat.jsonl"
META_PATH = ROOT / "kataho_questions.jsonl"
SPLIT_SEED = 1234
EXPECTED_ROLES = ["system", "user", "assistant"]
ACTION_RE = re.compile(r"<action>(.*?)</action>", re.DOTALL)


def load_rows() -> list[dict[str, Any]]:
    """Chat messages joined with their metadata (intent, target, lang...)."""
    rows = []
    with CHAT_PATH.open(encoding="utf-8") as chat_file, META_PATH.open(
        encoding="utf-8"
    ) as meta_file:
        for line_number, (chat_line, meta_line) in enumerate(
            zip(chat_file, meta_file, strict=True), start=1
        ):
            messages = json.loads(chat_line)["messages"]
            meta = json.loads(meta_line)
            if [m.get("role") for m in messages] != EXPECTED_ROLES:
                raise ValueError(f"line {line_number}: expected system/user/assistant")
            if messages[1]["content"] != meta["question"]:
                raise ValueError(f"line {line_number}: chat and metadata disagree")
            rows.append(
                {
                    "id": meta["id"],
                    "messages": messages,
                    "intent": meta["intent"],
                    "target": meta["target"],
                    "lang": meta["lang"],
                    "category": meta["category"],
                }
            )
    return rows


def split_rows(
    rows: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    by_target: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_target[(row["intent"], row["target"])].append(row)
    # Targets with fewer than 3 rows (e.g. unique Kataho codes) are pooled per
    # intent, so every intent still reaches validation and test.
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for (intent, target), group in by_target.items():
        groups[(intent, target) if len(group) >= 3 else (intent, "")].extend(group)
    rng = random.Random(SPLIT_SEED)
    split = {"train": [], "val": [], "test": []}
    for key in sorted(groups):
        group = sorted(groups[key], key=lambda row: row["id"])
        rng.shuffle(group)
        held = max(1, round(len(group) * 0.05)) if len(group) >= 3 else 0
        split["test"].extend(group[:held])
        split["val"].extend(group[held : 2 * held])
        split["train"].extend(group[2 * held :])
    return split


def cap_per_target(
    rows: list[dict[str, Any]], cap: int | None, seed: int = SPLIT_SEED
) -> list[dict[str, Any]]:
    """Keep at most `cap` rows of each (intent, target) group."""
    if cap is None:
        return list(rows)
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["intent"], row["target"])].append(row)
    rng = random.Random(seed)
    kept = []
    for key in sorted(groups):
        group = groups[key]
        kept.extend(group if len(group) <= cap else rng.sample(group, cap))
    rng.shuffle(kept)
    return kept


def load_split(name: str, cap: int | None = None) -> list[dict[str, Any]]:
    return cap_per_target(split_rows(load_rows())[name], cap)


def encode(tokenizer: Any, messages: list[dict[str, str]], max_length: int):
    """input_ids and labels; only the assistant reply is trained on."""
    prompt = tokenizer.apply_chat_template(
        messages[:2], tokenize=True, add_generation_prompt=True
    )["input_ids"]
    token_ids = tokenizer.apply_chat_template(messages, tokenize=True)["input_ids"]
    if token_ids[: len(prompt)] != prompt:
        raise ValueError("assistant prompt is not a token prefix")
    if len(token_ids) > max_length:
        raise ValueError(f"{len(token_ids)} tokens exceeds max length {max_length}")
    if len(token_ids) <= len(prompt):
        raise ValueError("assistant target is empty")
    return {
        "input_ids": token_ids,
        "labels": [-100] * len(prompt) + token_ids[len(prompt) :],
    }


def parse_reply(text: str) -> tuple[str, Any]:
    """Split an assistant reply into (spoken text, action dict or None)."""
    match = ACTION_RE.search(text)
    if not match:
        return text.strip(), None
    try:
        action = json.loads(match.group(1))
    except json.JSONDecodeError:
        action = "INVALID"
    return text[: match.start()].strip(), action
