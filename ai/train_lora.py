#!/usr/bin/env python3
"""CPU-friendly LoRA fine-tuning for Kataho chat data."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch.nn.utils import clip_grad_norm_
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
DATA_PATH = Path(__file__).with_name("kataho_chat.jsonl")
DEFAULT_OUTPUT = Path(__file__).parent / "outputs/kataho-smollm2-lora"
EXPECTED_ROLES = ["system", "user", "assistant"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_examples(
    path: Path, tokenizer: Any, max_length: int
) -> list[dict[str, list[int]]]:
    examples: list[dict[str, list[int]]] = []
    with path.open(encoding="utf-8") as data_file:
        for line_number, line in enumerate(data_file, start=1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from error
            messages = record.get("messages")
            if not isinstance(messages, list) or [
                message.get("role") for message in messages
            ] != EXPECTED_ROLES:
                raise ValueError(
                    f"{path}:{line_number}: expected system/user/assistant messages"
                )
            if any(not isinstance(message.get("content"), str) for message in messages):
                raise ValueError(f"{path}:{line_number}: message content must be text")

            prompt = tokenizer.apply_chat_template(
                messages[:2], tokenize=True, add_generation_prompt=True
            )["input_ids"]
            token_ids = tokenizer.apply_chat_template(
                messages, tokenize=True
            )["input_ids"]
            if token_ids[: len(prompt)] != prompt:
                raise ValueError(
                    f"{path}:{line_number}: assistant prompt is not a token prefix"
                )
            if len(token_ids) > max_length:
                raise ValueError(
                    f"{path}:{line_number}: {len(token_ids)} tokens exceeds "
                    f"--max-length={max_length}"
                )
            if len(token_ids) <= len(prompt):
                raise ValueError(f"{path}:{line_number}: assistant target is empty")
            examples.append(
                {
                    "input_ids": token_ids,
                    "labels": [-100] * len(prompt) + token_ids[len(prompt) :],
                }
            )
    if len(examples) < 2:
        raise ValueError(f"{path}: need at least two valid examples")
    return examples


def make_batches(
    examples: list[dict[str, list[int]]],
    batch_size: int,
    tokenizer: Any,
    shuffle: bool,
    rng: random.Random,
):
    indices = list(range(len(examples)))
    if shuffle:
        rng.shuffle(indices)
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        raise ValueError("The tokenizer must define a pad token")

    for start in range(0, len(indices), batch_size):
        batch = [examples[index] for index in indices[start : start + batch_size]]
        max_batch_length = max(len(item["input_ids"]) for item in batch)
        input_ids = [
            item["input_ids"] + [pad_id] * (max_batch_length - len(item["input_ids"]))
            for item in batch
        ]
        labels = [
            item["labels"] + [-100] * (max_batch_length - len(item["labels"]))
            for item in batch
        ]
        attention_mask = [
            [1] * len(item["input_ids"])
            + [0] * (max_batch_length - len(item["input_ids"]))
            for item in batch
        ]
        yield {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }


def evaluate(
    model: torch.nn.Module,
    examples: list[dict[str, list[int]]],
    batch_size: int,
    tokenizer: Any,
    rng: random.Random,
) -> float:
    model.eval()
    total_loss = 0.0
    total_target_tokens = 0
    with torch.inference_mode():
        for batch in make_batches(examples, batch_size, tokenizer, False, rng):
            target_tokens = int((batch["labels"] != -100).sum().item())
            output = model(**batch)
            total_loss += float(output.loss.item()) * target_tokens
            total_target_tokens += target_tokens
    model.train()
    return total_loss / total_target_tokens


def main() -> None:
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.gradient_accumulation_steps < 1:
        raise ValueError("epochs, batch size, and accumulation steps must be positive")
    if args.max_steps is not None and args.max_steps < 1:
        raise ValueError("--max-steps must be positive")
    if args.max_samples is not None and args.max_samples < 2:
        raise ValueError("--max-samples must be at least 2")
    if args.max_length < 2 or args.log_every < 1:
        raise ValueError("max length must be at least 2 and log interval positive")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {args.output_dir}. "
            "Choose a new --output-dir to preserve existing results."
        )

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    torch.set_num_threads(min(6, torch.get_num_threads()))
    print(f"Loading tokenizer: {MODEL_ID}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    examples = load_examples(args.data, tokenizer, args.max_length)
    rng.shuffle(examples)
    if args.max_samples is not None:
        examples = examples[: args.max_samples]
    validation_size = max(1, int(len(examples) * 0.05))
    validation_examples = examples[:validation_size]
    train_examples = examples[validation_size:]
    if not train_examples:
        raise ValueError("No training examples remain after the validation split")
    print(
        f"Examples: {len(train_examples)} train, {len(validation_examples)} validation",
        flush=True,
    )

    print(f"Loading base model: {MODEL_ID}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.float32, low_cpu_mem_usage=True
    )
    model.config.use_cache = False
    model = get_peft_model(
        model,
        LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            target_modules=["q_proj", "v_proj"],
        ),
    )
    model.print_trainable_parameters()

    before_loss = evaluate(
        model, validation_examples, args.batch_size, tokenizer, rng
    )
    print(f"Validation loss before training: {before_loss:.4f}", flush=True)

    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=args.learning_rate,
    )
    optimizer.zero_grad(set_to_none=True)
    optimizer_step = 0
    accumulated_loss = 0.0
    micro_batches = 0
    start_time = time.monotonic()
    model.train()

    for epoch in range(args.epochs):
        batches = make_batches(
            train_examples, args.batch_size, tokenizer, True, rng
        )
        for batch_index, batch in enumerate(batches, start=1):
            output = model(**batch)
            loss = output.loss
            (loss / args.gradient_accumulation_steps).backward()
            accumulated_loss += float(loss.detach().item())
            micro_batches += 1

            is_last_batch = batch_index * args.batch_size >= len(train_examples)
            if (
                micro_batches == args.gradient_accumulation_steps
                or is_last_batch
            ):
                clip_grad_norm_(
                    (parameter for parameter in model.parameters() if parameter.requires_grad),
                    max_norm=1.0,
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                optimizer_step += 1
                if (
                    optimizer_step == 1
                    or optimizer_step % args.log_every == 0
                    or (args.max_steps and optimizer_step >= args.max_steps)
                ):
                    elapsed = time.monotonic() - start_time
                    print(
                        f"epoch {epoch + 1}/{args.epochs} "
                        f"step {optimizer_step} "
                        f"loss {accumulated_loss / micro_batches:.4f} "
                        f"elapsed {elapsed / 60:.1f} min",
                        flush=True,
                    )
                accumulated_loss = 0.0
                micro_batches = 0
                if args.max_steps is not None and optimizer_step >= args.max_steps:
                    break
        if args.max_steps is not None and optimizer_step >= args.max_steps:
            break

    after_loss = evaluate(
        model, validation_examples, args.batch_size, tokenizer, rng
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    metadata = {
        "base_model": MODEL_ID,
        "data": str(args.data),
        "train_examples": len(train_examples),
        "validation_examples": len(validation_examples),
        "epochs_requested": args.epochs,
        "optimizer_steps": optimizer_step,
        "validation_loss_before": before_loss,
        "validation_loss_after": after_loss,
        "seed": args.seed,
        "method": "LoRA",
        "lora_rank": 8,
        "target_modules": ["q_proj", "v_proj"],
    }
    (args.output_dir / "training_metrics.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Validation loss after training: {after_loss:.4f}", flush=True)
    print(f"Saved LoRA adapter to: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
