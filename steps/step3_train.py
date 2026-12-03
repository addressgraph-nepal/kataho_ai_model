#!/usr/bin/env python3
"""STEP 3: train, in three separate stages. GPU PC. Run ONE stage, check its
result (README), and only then run the next.

  3a  .venv/bin/python steps/step3_train.py --stage repair   # fix the compressed model's English
  3b  .venv/bin/python steps/step3_train.py --stage chat     # teach it to hold a conversation
  3c  .venv/bin/python steps/step3_train.py --stage kataho   # teach it Kataho

Each stage starts from the previous stage's best model and saves its own:
  outputs/3a-repair/best -> outputs/3b-chat/best -> outputs/3c-kataho/best

3a  English text (FineWeb-Edu, ODC-By). The compressed model copies the full
    30-layer model (the "teacher", built automatically) word by word.
3b  General English chats (smol-smoltalk, Apache-2.0), again with the teacher.
3c  Kataho data from step 2, mixed with some general chats so it keeps its
    English. No teacher: the teacher does not know Kataho.

Interrupted? Run the same command with --resume. Every stage keeps the model
with the lowest validation loss in OUTPUT/best and logs to OUTPUT/log.jsonl.
Quick test of a stage (a minute): add --smoke.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

import kataho_common as kc

STAGES = {
    #           input model                       output dir             defaults
    "repair": (kc.BASE_DIR,                        "3a-repair", dict(lr=5e-4, kd=0.5, batch=32, max_length=512)),
    "chat":   (kc.OUTPUTS / "3a-repair/best",      "3b-chat",   dict(lr=3e-4, kd=0.5, batch=16, max_length=1024)),
    "kataho": (kc.OUTPUTS / "3b-chat/best",        "3c-kataho", dict(lr=1e-4, kd=0.0, batch=16, max_length=1024)),
}
FINEWEB = [f"datasets/HuggingFaceFW/fineweb-edu/sample/10BT/{i:03d}_00000.parquet" for i in range(14)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", required=True, choices=STAGES)
    parser.add_argument("--model", type=Path, help="Start from this model instead")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--kd-alpha", type=float, help="Weight of the teacher (0 = no teacher)")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--max-length", type=int)
    parser.add_argument("--tokens", type=float, default=200e6, help="3a: text tokens to read")
    parser.add_argument("--chats", type=int, default=150_000, help="3b: general chats to learn")
    parser.add_argument("--epochs", type=int, default=8, help="3c: passes over the Kataho data")
    parser.add_argument("--general-mix", type=float, default=0.3,
                        help="3c: general chats added, as a share of the Kataho rows")
    parser.add_argument("--eval-every", type=int, default=500, help="Steps (3c: each epoch)")
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Tiny run to test the setup")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    source, folder, defaults = STAGES[args.stage]
    args.model = args.model or source
    args.output_dir = args.output_dir or kc.OUTPUTS / folder
    args.learning_rate = args.learning_rate or defaults["lr"]
    args.kd_alpha = defaults["kd"] if args.kd_alpha is None else args.kd_alpha
    args.batch_size = args.batch_size or defaults["batch"]
    args.max_length = args.max_length or defaults["max_length"]
    if args.smoke:
        args.tokens, args.chats, args.epochs = 64 * 512 * 2, 64, 1
        args.batch_size, args.eval_every, args.log_every = 4, 10, 1
    return args


# ───────────── data ─────────────

class TextBlocks:
    """English web text packed into blocks of max_length tokens (stage 3a).
    Position (file, row group) is saved so --resume continues where it was."""

    def __init__(self, tokenizer, length, position=None):
        from huggingface_hub import HfFileSystem

        self.fs, self.tokenizer, self.length = HfFileSystem(), tokenizer, length
        self.file, self.group = (position or {"file": 0, "group": 0}).values()
        self.buffer: list[int] = []
        self.docs: list[str] = []

    def position(self):
        return {"file": self.file, "group": self.group}

    def _refill(self):
        import pyarrow.parquet as pq

        while not self.docs:
            with self.fs.open(FINEWEB[self.file % len(FINEWEB)]) as handle:
                parquet = pq.ParquetFile(handle)
                if self.group >= parquet.num_row_groups:
                    self.file, self.group = self.file + 1, 0
                    continue
                self.docs = parquet.read_row_group(self.group, columns=["text"]).column(0).to_pylist()
                self.group += 1

    def block(self) -> list[int]:
        eos = self.tokenizer.eos_token_id
        while len(self.buffer) < self.length:
            self._refill()
            self.buffer += self.tokenizer(self.docs.pop(), add_special_tokens=False)["input_ids"] + [eos]
        out, self.buffer = self.buffer[: self.length], self.buffer[self.length:]
        return out


def encode_all(tokenizer, chats, max_length):
    out = []
    for messages in chats:
        encoded = kc.encode(tokenizer, messages, max_length)
        if encoded:
            out.append(encoded)
    return out


def batches(examples, batch_size, rng):
    """Shuffled batches of similar length (less padding)."""
    order = list(range(len(examples)))
    rng.shuffle(order)
    groups = []
    for start in range(0, len(order), batch_size * 50):
        part = sorted(order[start : start + batch_size * 50], key=lambda i: len(examples[i]["input_ids"]))
        groups += [part[i : i + batch_size] for i in range(0, len(part), batch_size)]
    rng.shuffle(groups)
    return groups


def collate(examples, pad_id, device):
    width = max(len(e["input_ids"]) for e in examples)
    pad = lambda values, fill: values + [fill] * (width - len(values))
    return {
        "input_ids": torch.tensor([pad(e["input_ids"], pad_id) for e in examples], device=device),
        "labels": torch.tensor([pad(e["labels"], -100) for e in examples], device=device),
        "attention_mask": torch.tensor([pad([1] * len(e["input_ids"]), 0) for e in examples],
                                       device=device),
    }


# ───────────── training ─────────────

def kd_loss(student_logits, teacher_logits, labels, temperature=2.0):
    mask = labels[:, 1:] != -100
    s = student_logits[:, :-1][mask].float() / temperature
    t = teacher_logits[:, :-1][mask].float() / temperature
    return F.kl_div(F.log_softmax(s, -1), F.log_softmax(t, -1), log_target=True,
                    reduction="batchmean") * temperature ** 2


def main() -> None:
    args = parse_args()
    out = args.output_dir
    if out.exists() and any(out.iterdir()) and not args.resume:
        raise SystemExit(f"{out} is not empty. Add --resume to continue it, or remove it to restart.")
    if not (args.model / "config.json").exists():
        previous = {"chat": "3a (--stage repair)", "kataho": "3b (--stage chat)"}.get(args.stage)
        raise SystemExit(f"{args.model} not found." + (f" Run step {previous} first." if previous else ""))
    if args.stage == "kataho" and not (kc.BUILT_DIR / "train.jsonl").exists():
        raise SystemExit("data/built/train.jsonl not found. Run step 2 first.")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp = torch.bfloat16 if bf16 else torch.float16
    autocast = lambda: torch.autocast(device.type, dtype=amp, enabled=device.type == "cuda")
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda" and not bf16)
    print(f"Stage {args.stage}: {args.model} -> {out}\nDevice: {device}"
          + (f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else
             "  (WARNING: no GPU, this will be very slow)"), flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    checkpoint = out / "checkpoint"
    resuming = args.resume and (checkpoint / "trainer_state.pt").exists()
    model = AutoModelForCausalLM.from_pretrained(checkpoint if resuming else args.model,
                                                 dtype=torch.float32).to(device)
    model.config.use_cache = False
    teacher = None
    if args.kd_alpha > 0:
        teacher_dir = kc.make_teacher()
        teacher = AutoModelForCausalLM.from_pretrained(
            teacher_dir, dtype=amp if device.type == "cuda" else torch.float32).to(device).eval()

    # Data and number of steps for this stage.
    stream = None
    val_chats = list(kc.smoltalk_chats("test", limit=200 if not args.smoke else 8))
    if args.stage == "repair":
        tokens_per_step = args.batch_size * args.max_length * args.gradient_accumulation_steps
        total_steps = max(1, int(args.tokens // tokens_per_step))
        val_sets = {"english_chat": encode_all(tokenizer, val_chats, args.max_length)}
    elif args.stage == "chat":
        print(f"Loading {args.chats:,} chats from smol-smoltalk...", flush=True)
        train = encode_all(tokenizer, kc.smoltalk_chats("train", limit=args.chats), args.max_length)
        steps_per_pass = math.ceil(len(train) / args.batch_size / args.gradient_accumulation_steps)
        total_steps = steps_per_pass
        val_sets = {"english_chat": encode_all(tokenizer, val_chats, args.max_length)}
    else:
        kataho_rows = kc.read_jsonl(kc.BUILT_DIR / "train.jsonl")
        if args.smoke:
            kataho_rows = kataho_rows[:64]
        kataho_train = encode_all(tokenizer, [r["messages"] for r in kataho_rows], args.max_length)
        general_needed = int(len(kataho_train) * args.general_mix) * args.epochs
        # Chats not used in stage 3b (which read the first --chats).
        general = encode_all(tokenizer, kc.smoltalk_chats("train", limit=general_needed,
                                                         skip=args.chats), args.max_length)
        per_epoch = len(kataho_train) + len(general) // args.epochs
        total_steps = math.ceil(per_epoch / args.batch_size / args.gradient_accumulation_steps) * args.epochs
        val_sets = {
            "kataho": encode_all(tokenizer, [r["messages"] for r in kc.read_jsonl(kc.BUILT_DIR / "val.jsonl")],
                                 args.max_length),
            "english_chat": encode_all(tokenizer, val_chats, args.max_length),
        }
        args.eval_every = math.ceil(per_epoch / args.batch_size / args.gradient_accumulation_steps)
    main_val = "kataho" if args.stage == "kataho" else "english_chat"

    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                                   {"params": no_decay, "weight_decay": 0.0}],
                                  lr=args.learning_rate, betas=(0.9, 0.95),
                                  fused=device.type == "cuda")
    warmup = max(1, int(total_steps * 0.03))
    schedule = lambda s: (s + 1) / warmup if s < warmup else \
        0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warmup) / max(1, total_steps - warmup))))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    state = {"step": 0, "best": float("inf"), "stream": None}
    if resuming:
        saved = torch.load(checkpoint / "trainer_state.pt", weights_only=False)
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        state = saved["state"]
        print(f"Resumed at step {state['step']}/{total_steps}", flush=True)
    if args.stage == "repair":
        stream = TextBlocks(tokenizer, args.max_length, state["stream"])

    # The sequence of batches is fixed by the seed, so a resumed run skips the
    # batches it already did and continues with the same ones.
    def batch_plan():
        if args.stage == "repair":
            while True:
                yield [{"input_ids": b, "labels": b} for b in (stream.block() for _ in range(args.batch_size))]
        epochs = 1 if args.stage == "chat" else args.epochs
        for epoch in range(epochs):
            examples = train if args.stage == "chat" else \
                kataho_train + general[epoch * len(general) // epochs:(epoch + 1) * len(general) // epochs]
            for indices in batches(examples, args.batch_size, random.Random(args.seed + epoch)):
                yield [examples[i] for i in indices]

    def evaluate():
        model.eval()
        losses = {}
        with torch.inference_mode(), autocast():
            for name, examples in val_sets.items():
                total = count = 0
                for start in range(0, len(examples), args.batch_size):
                    batch = collate(examples[start : start + args.batch_size], pad_id, device)
                    n = int((batch["labels"][:, 1:] != -100).sum())
                    total += float(model(**batch).loss) * n
                    count += n
                losses[name] = total / max(1, count)
        model.train()
        return losses

    def save(path, trainer_state):
        path.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(path, max_shard_size="45MB")
        tokenizer.save_pretrained(path)
        if trainer_state:
            state["stream"] = stream.position() if stream else None
            torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                        "scaler": scaler.state_dict(), "state": state}, path / "trainer_state.pt")

    log = (out / "log.jsonl")
    out.mkdir(parents=True, exist_ok=True)

    def record(entry):
        with log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry) + "\n")

    if not resuming:
        losses = evaluate()
        record({"step": 0, "val": losses})
        print(f"Validation loss before training: " +
              ", ".join(f"{k} {v:.3f}" for k, v in losses.items()), flush=True)

    plan = batch_plan()
    if args.stage != "repair":
        for _ in range(state["step"] * args.gradient_accumulation_steps):
            next(plan)
    model.train()
    start, start_step, running = time.monotonic(), state["step"], 0.0
    while state["step"] < total_steps:
        for _ in range(args.gradient_accumulation_steps):
            try:
                examples = next(plan)
            except StopIteration:
                break
            batch = collate(examples, pad_id, device)
            with autocast():
                output = model(**batch)
                loss = output.loss
                if teacher is not None:
                    with torch.no_grad():
                        teacher_logits = teacher(input_ids=batch["input_ids"],
                                                 attention_mask=batch["attention_mask"]).logits
                    loss = (1 - args.kd_alpha) * loss + args.kd_alpha * kd_loss(
                        output.logits, teacher_logits, batch["labels"])
            scaler.scale(loss / args.gradient_accumulation_steps).backward()
            running += float(loss.detach()) / args.gradient_accumulation_steps
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        state["step"] += 1
        step = state["step"]

        if step % args.log_every == 0 or step == 1:
            rate = (step - start_step) / (time.monotonic() - start)
            done = min(args.log_every, step) if step > 1 else 1
            print(f"step {step}/{total_steps} loss {running / done:.4f} "
                  f"lr {scheduler.get_last_lr()[0]:.1e} eta {(total_steps - step) / rate / 3600:.1f}h",
                  flush=True)
            record({"step": step, "train_loss": running / done})
            running = 0.0
        if step % args.eval_every == 0 or step == total_steps:
            losses = evaluate()
            improved = losses[main_val] < state["best"]
            if improved:
                state["best"] = losses[main_val]
                save(out / "best", trainer_state=False)
            record({"step": step, "val": losses, "best": improved})
            print(f"step {step} validation loss: " + ", ".join(f"{k} {v:.3f}" for k, v in losses.items())
                  + ("  (best, saved)" if improved else ""), flush=True)
            save(checkpoint, trainer_state=True)

    print(f"\nDone. Best model: {out / 'best'} (validation {main_val} loss {state['best']:.3f})")
    print("Check it before the next stage: .venv/bin/python steps/step4_test.py "
          f"--model {out / 'best'}" + (" --kataho" if args.stage == "kataho" else ""))


if __name__ == "__main__":
    main()
