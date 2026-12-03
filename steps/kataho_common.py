"""Shared code for the step scripts: paths, the system prompt, data loading,
tokenizing chats, and building the teacher model."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent  # repo root (this file is in steps/)
DATA_DIR = ROOT / "data"
BUILT_DIR = DATA_DIR / "built"
BASE_DIR = ROOT / "models/kataho-base"         # compressed model, in git
TEACHER_DIR = ROOT / "models/kataho-teacher"   # full-size model, rebuilt by step 3 (not in git)
OUTPUTS = ROOT / "outputs"                     # training results (not in git)
SOURCE_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"  # Apache-2.0

# The app must send exactly this system prompt (see README, "Use it in the app").
SYSTEM_PROMPT = (
    "You are the Kataho assistant. Answer questions about Kataho and open screens "
    "in the Kataho app. Reply in English."
)
# Plain ChatML. SmolLM2's own template adds "You are a helpful AI assistant named
# SmolLM" when there is no system message; this one adds nothing.
CHAT_TEMPLATE = (
    "{% for message in messages %}{{ '<|im_start|>' + message['role'] + '\n' + "
    "message['content'] + '<|im_end|>' + '\n' }}{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)
ACTION_RE = re.compile(r"<action>(.*?)</action>", re.DOTALL)
SMOLTALK = "datasets/HuggingFaceTB/smol-smoltalk/data"  # Apache-2.0


def load_yaml(name: str) -> Any:
    """Load a data file. Every value must be text: unquoted yes / no / on / off
    in YAML silently become True / False, so they are rejected here."""
    import yaml

    data = yaml.safe_load((DATA_DIR / name).read_text(encoding="utf-8"))

    def check(value, where):
        if isinstance(value, dict):
            for key, item in value.items():
                check(item, f"{where}.{key}")
        elif isinstance(value, list):
            for index, item in enumerate(value):
                check(item, f"{where}[{index}]")
        elif not isinstance(value, str) and value is not None:
            raise ValueError(f"{name} {where}: {value!r} is not text; put it in quotes")

    check(data, "")
    return data


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def encode(tokenizer: Any, messages: list[dict[str, str]], max_length: int) -> dict | None:
    """input_ids and labels. Only assistant replies are learned (all of them in
    a multi-turn chat). Returns None if the chat is longer than max_length."""
    ids = tokenizer.apply_chat_template(messages, tokenize=True)["input_ids"]
    if len(ids) > max_length:
        return None
    labels = [-100] * len(ids)
    for i, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        prompt = tokenizer.apply_chat_template(
            messages[:i], tokenize=True, add_generation_prompt=True)["input_ids"]
        start = len(prompt)
        end = len(tokenizer.apply_chat_template(messages[: i + 1], tokenize=True)["input_ids"])
        if ids[:start] != prompt:
            raise ValueError("chat template is not prefix-stable")
        # Learn the reply and its <|im_end|>, not the newline after it.
        labels[start : end - 1] = ids[start : end - 1]
    if all(label == -100 for label in labels):
        return None
    return {"input_ids": ids, "labels": labels}


def parse_reply(text: str) -> tuple[str, Any]:
    """Split a reply into (text, action dict, or None, or "INVALID")."""
    match = ACTION_RE.search(text)
    if not match:
        return text.strip(), None
    try:
        action = json.loads(match.group(1))
    except json.JSONDecodeError:
        action = "INVALID"
    return text[: match.start()].strip(), action


def smoltalk_chats(split: str = "train", limit: int | None = None, skip: int = 0):
    """Yield general English chats (list of messages) from smol-smoltalk."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    files = sorted(f for f in fs.ls(SMOLTALK, detail=False) if f"/{split}-" in f)
    seen = 0
    for path in files:
        with fs.open(path) as handle:
            parquet = pq.ParquetFile(handle)
            for group in range(parquet.num_row_groups):
                for row in parquet.read_row_group(group, columns=["messages"]).to_pylist():
                    messages = [{"role": m["role"], "content": m["content"]}
                                for m in row["messages"]]
                    if not messages or messages[-1]["role"] != "assistant":
                        continue
                    seen += 1
                    if seen <= skip:
                        continue
                    yield messages
                    if limit and seen - skip >= limit:
                        return


def make_teacher(base_dir: Path = BASE_DIR, out_dir: Path = TEACHER_DIR) -> Path:
    """The full 30-layer SmolLM2 with the same trimmed vocabulary as the base
    model, so it can teach the compressed model (distillation). Rebuilt from
    Hugging Face and base_info.json; not stored in git."""
    if (out_dir / "config.json").exists():
        return out_dir
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    info = json.loads((base_dir / "base_info.json").read_text())
    keep = info["kept_old_ids"]
    model = AutoModelForCausalLM.from_pretrained(info["source_model"], dtype=torch.float32)
    old = model.get_input_embeddings().weight.detach().clone()
    model.resize_token_embeddings(len(keep))
    with torch.no_grad():
        model.get_input_embeddings().weight.copy_(old[keep])
    model.tie_weights()
    model.config.vocab_size = len(keep)
    base_config = json.loads((base_dir / "config.json").read_text())
    for name in ("bos_token_id", "eos_token_id", "pad_token_id"):
        setattr(model.config, name, base_config.get(name))
        if model.generation_config is not None:
            setattr(model.generation_config, name, base_config.get(name))
    out_dir.mkdir(parents=True, exist_ok=True)
    model.to(torch.bfloat16).save_pretrained(out_dir, max_shard_size="45MB")
    AutoTokenizer.from_pretrained(base_dir).save_pretrained(out_dir)
    print(f"Teacher model built: {out_dir}", flush=True)
    return out_dir
