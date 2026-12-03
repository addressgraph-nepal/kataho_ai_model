#!/usr/bin/env python3
"""Continued pre-training on Nepali (and some English) web text. GPU PC step.

The Nepali pieces added by extend_nepali.py start from rough guesses, and
SmolLM2 saw little Nepali. Reading plain Nepali text teaches the model the new
pieces and fluent Nepali before it learns Kataho commands (train.py).
English text is mixed in (--english-ratio) so the model keeps its English.

Data is streamed from Hugging Face (no full download needed):
  Nepali:  HuggingFaceFW/fineweb-2, npi_Deva  (license ODC-By)
  English: HuggingFaceFW/fineweb-edu, sample/10BT  (license ODC-By)
Validation uses FineWeb-2's separate npi_Deva test file.

Saves OUTPUT/final when done and a resumable OUTPUT/checkpoint along the way
(re-run with --resume). Train on Kataho afterwards with:
  train.py --model OUTPUT/final ...
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch
from huggingface_hub import HfFileSystem
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).parent
NEPALI_FILES = [
    "datasets/HuggingFaceFW/fineweb-2/data/npi_Deva/train/000_00000.parquet",
    "datasets/HuggingFaceFW/fineweb-2/data/npi_Deva/train/001_00000.parquet",
]
ENGLISH_FILES = [f"datasets/HuggingFaceFW/fineweb-edu/sample/10BT/{i:03d}_00000.parquet"
                 for i in range(14)]
NEPALI_VALIDATION = "datasets/HuggingFaceFW/fineweb-2/data/npi_Deva/test/000_00000.parquet"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "models/smollm2-pruned")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/student-pre")
    parser.add_argument("--max-tokens", type=float, default=300e6, help="Training tokens")
    parser.add_argument("--english-ratio", type=float, default=0.2)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.02)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--validation-docs", type=int, default=500)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


class TextStream:
    """Packs documents from parquet files into fixed-length token blocks.

    Position is tracked as (file index, row group index) so a resumed run
    continues from the next unread row group.
    """

    def __init__(self, files, tokenizer, seq_len, file_index=0, row_group=0):
        self.files, self.tokenizer, self.seq_len = files, tokenizer, seq_len
        self.file_index, self.row_group = file_index, row_group
        self.buffer: list[int] = []
        self.fs = HfFileSystem()
        self._parquet = None

    def position(self):
        return {"file_index": self.file_index, "row_group": self.row_group}

    def _load_next_group(self):
        while True:
            if self._parquet is None:
                path = self.files[self.file_index % len(self.files)]
                self._parquet = pq.ParquetFile(self.fs.open(path, block_size=64 * 2**20))
            if self.row_group < self._parquet.num_row_groups:
                texts = self._parquet.read_row_group(self.row_group, columns=["text"]) \
                    .column("text").to_pylist()
                self.row_group += 1
                ids = self.tokenizer(texts, add_special_tokens=False)["input_ids"]
                for doc in ids:
                    self.buffer.extend(doc + [self.tokenizer.eos_token_id])
                return
            self.file_index += 1
            self.row_group = 0
            self._parquet = None

    def next_block(self) -> list[int]:
        while len(self.buffer) < self.seq_len:
            self._load_next_group()
        block, self.buffer = self.buffer[: self.seq_len], self.buffer[self.seq_len :]
        return block


def validation_blocks(tokenizer, seq_len, docs):
    table = pq.ParquetFile(HfFileSystem().open(NEPALI_VALIDATION)).read_row_groups(
        [0], columns=["text"])
    buffer, blocks = [], []
    for doc in tokenizer(table.column("text").to_pylist()[:docs], add_special_tokens=False)["input_ids"]:
        buffer.extend(doc + [tokenizer.eos_token_id])
        while len(buffer) >= seq_len:
            blocks.append(buffer[:seq_len])
            buffer = buffer[seq_len:]
    return blocks


def main() -> None:
    args = parse_args()
    out = args.output_dir
    if out.exists() and any(out.iterdir()) and not args.resume:
        raise FileExistsError(f"{out} is not empty. Use --resume or a new --output-dir.")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    def autocast():
        return torch.autocast(device.type, dtype=amp_dtype, enabled=device.type == "cuda")
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda" and not use_bf16)
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(device)})"
                                 if device.type == "cuda" else ""), flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    resume_dir = out / "checkpoint"
    resuming = args.resume and (resume_dir / "trainer_state.pt").exists()
    model = AutoModelForCausalLM.from_pretrained(
        resume_dir if resuming else args.model, dtype=torch.float32).to(device)
    model.config.use_cache = False
    model.train()
    print(f"Model: {args.model} ({sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters)")

    tokens_per_step = args.batch_size * args.gradient_accumulation_steps * args.seq_len
    total_steps = math.ceil(args.max_tokens / tokens_per_step)
    warmup = max(1, int(total_steps * args.warmup_ratio))
    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=args.learning_rate, betas=(0.9, 0.95), fused=device.type == "cuda")
    def lr_factor(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)

    state = {"step": 0, "nepali": {"file_index": 0, "row_group": 0},
             "english": {"file_index": 0, "row_group": 0}, "history": []}
    if resuming:
        saved = torch.load(resume_dir / "trainer_state.pt", weights_only=False)
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        state = saved["state"]
        print(f"Resumed at step {state['step']}", flush=True)
    nepali = TextStream(NEPALI_FILES, tokenizer, args.seq_len, **state["nepali"])
    english = TextStream(ENGLISH_FILES, tokenizer, args.seq_len, **state["english"])
    rng = random.Random(args.seed + state["step"])

    val_blocks = validation_blocks(tokenizer, args.seq_len, args.validation_docs)
    def evaluate():
        model.eval()
        losses = []
        with torch.inference_mode(), autocast():
            for start in range(0, len(val_blocks), args.batch_size):
                batch = torch.tensor(val_blocks[start : start + args.batch_size], device=device)
                losses.append(float(model(input_ids=batch, labels=batch).loss) * len(batch))
        model.train()
        loss = sum(losses) / len(val_blocks)
        state["history"].append({"step": state["step"], "nepali_val_loss": loss})
        print(f"step {state['step']} Nepali validation loss {loss:.4f} "
              f"(perplexity {math.exp(min(loss, 20)):.1f})", flush=True)

    def save(path: Path, with_state: bool):
        path.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(path, max_shard_size="45MB")
        tokenizer.save_pretrained(path)
        if with_state:
            state["nepali"], state["english"] = nepali.position(), english.position()
            torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                        "scaler": scaler.state_dict(), "state": state}, path / "trainer_state.pt")

    print(f"Training {total_steps} steps x {tokens_per_step} tokens "
          f"= {total_steps * tokens_per_step / 1e6:.0f}M tokens, "
          f"{100 * args.english_ratio:.0f}% English", flush=True)
    if not resuming:
        evaluate()
    start, start_step = time.monotonic(), state["step"]
    running = 0.0
    while state["step"] < total_steps:
        for _ in range(args.gradient_accumulation_steps):
            blocks = [(english if rng.random() < args.english_ratio else nepali).next_block()
                      for _ in range(args.batch_size)]
            batch = torch.tensor(blocks, device=device)
            with autocast():
                loss = model(input_ids=batch, labels=batch).loss
            scaler.scale(loss / args.gradient_accumulation_steps).backward()
            running += float(loss.detach()) / args.gradient_accumulation_steps
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        state["step"] += 1

        if state["step"] % args.log_every == 0 or state["step"] == 1:
            elapsed = time.monotonic() - start
            rate = (state["step"] - start_step) / elapsed
            denominator = args.log_every if state["step"] > 1 else 1
            print(f"step {state['step']}/{total_steps} loss {running / denominator:.4f} "
                  f"lr {scheduler.get_last_lr()[0]:.2e} {rate * tokens_per_step / 1e3:.0f}k tok/s "
                  f"eta {(total_steps - state['step']) / rate / 3600:.1f}h", flush=True)
            running = 0.0
        if state["step"] % args.eval_every == 0:
            evaluate()
        if state["step"] % args.save_every == 0:
            save(resume_dir, with_state=True)

    evaluate()
    save(out / "final", with_state=False)
    save(resume_dir, with_state=True)
    (out / "pretrain_metrics.json").write_text(json.dumps({
        "model": str(args.model), "steps": state["step"],
        "tokens": state["step"] * tokens_per_step, "history": state["history"],
        "args": {k: str(v) for k, v in vars(args).items()},
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Done. Model: {out / 'final'}")


if __name__ == "__main__":
    main()
