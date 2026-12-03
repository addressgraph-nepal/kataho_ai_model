#!/usr/bin/env python3
"""Full fine-tuning for the Kataho model, on GPU (CUDA) or CPU.

Trains every weight (not LoRA), because a pruned model must re-learn how its
remaining layers fit together. Optionally distils from a teacher (a bigger
model already fine-tuned on Kataho with this script, sharing the tokenizer):
the student then also learns to match the teacher's predictions.

Saves the best model (lowest validation loss) to OUTPUT/best and a resumable
checkpoint to OUTPUT/checkpoint. Re-run with --resume after an interruption.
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

import kataho_data

ROOT = Path(__file__).parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "models/smollm2-pruned")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/kataho-student")
    parser.add_argument("--teacher", type=Path, help="Fine-tuned teacher for distillation")
    parser.add_argument("--kd-alpha", type=float, default=0.5, help="Weight of the teacher loss")
    parser.add_argument("--kd-temperature", type=float, default=2.0)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--cap-per-target", type=int, default=800,
                        help="Max training rows per (intent, target); 0 = use all")
    parser.add_argument("--val-cap-per-target", type=int, default=30)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-steps", type=int, help="Stop early (smoke tests)")
    parser.add_argument("--eval-every", type=int, help="Steps between evaluations (default: each epoch)")
    parser.add_argument("--save-every", type=int, default=500, help="Steps between checkpoints")
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--device", default="auto", help="auto, cuda, cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def make_batches(examples, batch_size, seed):
    """Shuffle, then group similar lengths so batches carry little padding."""
    rng = random.Random(seed)
    order = list(range(len(examples)))
    rng.shuffle(order)
    chunk = batch_size * 50
    batches = []
    for start in range(0, len(order), chunk):
        part = sorted(order[start : start + chunk], key=lambda i: len(examples[i]["input_ids"]))
        batches.extend(part[i : i + batch_size] for i in range(0, len(part), batch_size))
    rng.shuffle(batches)
    return batches


def collate(examples, indices, pad_id, device):
    batch = [examples[i] for i in indices]
    width = max(len(item["input_ids"]) for item in batch)
    def pad(values, fill):
        return values + [fill] * (width - len(values))
    return {
        "input_ids": torch.tensor([pad(e["input_ids"], pad_id) for e in batch], device=device),
        "labels": torch.tensor([pad(e["labels"], -100) for e in batch], device=device),
        "attention_mask": torch.tensor(
            [pad([1] * len(e["input_ids"]), 0) for e in batch], device=device
        ),
    }


def distillation_loss(student_logits, teacher_logits, labels, temperature):
    mask = labels[:, 1:] != -100
    student = student_logits[:, :-1][mask].float() / temperature
    teacher = teacher_logits[:, :-1][mask].float() / temperature
    return F.kl_div(
        F.log_softmax(student, dim=-1), F.log_softmax(teacher, dim=-1),
        log_target=True, reduction="batchmean",
    ) * temperature**2


def evaluate(model, examples, batch_size, pad_id, device, autocast):
    model.eval()
    total, tokens = 0.0, 0
    with torch.inference_mode(), autocast():
        for indices in make_batches(examples, batch_size, seed=0):
            batch = collate(examples, indices, pad_id, device)
            count = int((batch["labels"][:, 1:] != -100).sum())
            total += float(model(**batch).loss) * count
            tokens += count
    model.train()
    return total / tokens


def main() -> None:
    args = parse_args()
    out = args.output_dir
    if out.exists() and any(out.iterdir()) and not args.resume:
        raise FileExistsError(f"{out} is not empty. Use --resume or a new --output-dir.")
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    use_fp16 = device.type == "cuda" and not use_bf16
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    def autocast():
        return torch.autocast(device.type, dtype=amp_dtype, enabled=device.type == "cuda")
    scaler = torch.amp.GradScaler(enabled=use_fp16)
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(device)}, "
          f"{'bf16' if use_bf16 else 'fp16'})" if device.type == "cuda" else ""), flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    split = kataho_data.split_rows(kataho_data.load_rows())
    train_rows = kataho_data.cap_per_target(split["train"], args.cap_per_target or None, args.seed)
    if args.max_train_samples:
        train_rows = train_rows[: args.max_train_samples]
    val_rows = kataho_data.cap_per_target(split["val"], args.val_cap_per_target)
    encode = lambda rows: [kataho_data.encode(tokenizer, r["messages"], args.max_length) for r in rows]
    train_examples, val_examples = encode(train_rows), encode(val_rows)
    print(f"Examples: {len(train_examples)} train, {len(val_examples)} validation", flush=True)

    resume_dir = out / "checkpoint"
    load_from = resume_dir if args.resume and (resume_dir / "trainer_state.pt").exists() else args.model
    model = AutoModelForCausalLM.from_pretrained(load_from, dtype=torch.float32).to(device)
    model.config.use_cache = False
    model.train()
    print(f"Model: {load_from} ({sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters)")

    teacher = None
    if args.teacher:
        teacher = AutoModelForCausalLM.from_pretrained(
            args.teacher, dtype=amp_dtype if device.type == "cuda" else torch.float32
        ).to(device).eval()
        if teacher.config.vocab_size != model.config.vocab_size:
            raise ValueError("Teacher and student must share the same tokenizer/vocabulary")
        print(f"Teacher: {args.teacher}", flush=True)

    decay = [p for n, p in model.named_parameters() if p.ndim >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=args.learning_rate, betas=(0.9, 0.95),
        fused=device.type == "cuda",
    )
    batches_per_epoch = math.ceil(len(train_examples) / args.batch_size)
    steps_per_epoch = math.ceil(batches_per_epoch / args.gradient_accumulation_steps)
    total_steps = args.max_steps or steps_per_epoch * args.epochs
    warmup = max(1, int(total_steps * args.warmup_ratio))
    def lr_factor(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)

    state = {"step": 0, "epoch": 0, "batch": 0, "best_val_loss": float("inf"), "history": []}
    if load_from == resume_dir:
        saved = torch.load(resume_dir / "trainer_state.pt", weights_only=False)
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        state = saved["state"]
        print(f"Resumed at epoch {state['epoch'] + 1}, step {state['step']}", flush=True)
    else:
        val_loss = evaluate(model, val_examples, args.batch_size, pad_id, device, autocast)
        state["history"].append({"step": 0, "val_loss": val_loss})
        print(f"Validation loss before training: {val_loss:.4f}", flush=True)

    def save(path: Path, with_trainer_state: bool):
        path.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(path, max_shard_size="45MB")
        tokenizer.save_pretrained(path)
        if with_trainer_state:
            torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                        "scaler": scaler.state_dict(), "state": state}, path / "trainer_state.pt")

    def run_eval():
        val_loss = evaluate(model, val_examples, args.batch_size, pad_id, device, autocast)
        state["history"].append({"step": state["step"], "val_loss": val_loss})
        improved = val_loss < state["best_val_loss"]
        if improved:
            state["best_val_loss"] = val_loss
            save(out / "best", with_trainer_state=False)
        print(f"step {state['step']} validation loss {val_loss:.4f}"
              + ("  (best, saved)" if improved else ""), flush=True)

    start = time.monotonic()
    start_step = state["step"]
    running, micro = 0.0, 0
    done = False
    while state["epoch"] < args.epochs and not done:
        batches = make_batches(train_examples, args.batch_size, seed=args.seed + state["epoch"])
        while state["batch"] < len(batches):
            batch = collate(train_examples, batches[state["batch"]], pad_id, device)
            with autocast():
                output = model(**batch)
                loss = output.loss
                if teacher is not None:
                    with torch.no_grad():
                        teacher_logits = teacher(**{k: v for k, v in batch.items() if k != "labels"}).logits
                    kd = distillation_loss(output.logits, teacher_logits, batch["labels"], args.kd_temperature)
                    loss = (1 - args.kd_alpha) * loss + args.kd_alpha * kd
            scaler.scale(loss / args.gradient_accumulation_steps).backward()
            running += float(loss.detach())
            micro += 1
            state["batch"] += 1
            last_batch = state["batch"] == len(batches)
            if micro % args.gradient_accumulation_steps and not last_batch:
                continue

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
                remaining = (total_steps - state["step"]) / rate if rate else 0
                print(f"epoch {state['epoch'] + 1}/{args.epochs} step {state['step']}/{total_steps} "
                      f"loss {running / micro:.4f} lr {scheduler.get_last_lr()[0]:.2e} "
                      f"elapsed {elapsed / 60:.1f}m eta {remaining / 60:.1f}m", flush=True)
            running, micro = 0.0, 0

            if args.eval_every and state["step"] % args.eval_every == 0:
                run_eval()
            if state["step"] % args.save_every == 0:
                save(resume_dir, with_trainer_state=True)
            if args.max_steps and state["step"] >= args.max_steps:
                done = True
                break
        if not done:
            state["epoch"] += 1
            state["batch"] = 0
            if not args.eval_every:
                run_eval()
            save(resume_dir, with_trainer_state=True)

    if args.eval_every is None and done:
        run_eval()
    save(resume_dir, with_trainer_state=True)
    (out / "training_metrics.json").write_text(json.dumps({
        "model": str(args.model), "teacher": str(args.teacher) if args.teacher else None,
        "train_examples": len(train_examples), "validation_examples": len(val_examples),
        "steps": state["step"], "best_val_loss": state["best_val_loss"],
        "history": state["history"], "args": {k: str(v) for k, v in vars(args).items()},
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Done. Best model: {out / 'best'} (validation loss {state['best_val_loss']:.4f})")


if __name__ == "__main__":
    main()
