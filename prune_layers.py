#!/usr/bin/env python3
"""Remove the least useful transformer layers from the (trimmed) model.

Each layer's importance is measured on Kataho validation examples as
1 - cosine(hidden state before the layer, hidden state after it): a layer that
barely changes the hidden state can be removed with the least damage
(the "block influence" score from ShortGPT). The first and last layers are
always kept. The pruned model must then be re-trained (train.py) to recover.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import kataho_data

ROOT = Path(__file__).parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "models/smollm2-nepali")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "models/smollm2-pruned")
    parser.add_argument("--keep-layers", type=int, default=14)
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--max-length", type=int, default=512)
    return parser.parse_args()


def assistant_loss(model, examples) -> float:
    total, count = 0.0, 0
    with torch.inference_mode():
        for example in examples:
            input_ids = torch.tensor([example["input_ids"]])
            labels = torch.tensor([example["labels"]])
            tokens = int((labels[:, 1:] != -100).sum())
            total += float(model(input_ids=input_ids, labels=labels).loss) * tokens
            count += tokens
    return total / count


def main() -> None:
    args = parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {args.output_dir}")
    torch.set_num_threads(max(1, torch.get_num_threads()))

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    model.eval()
    layers = model.model.layers
    total_layers = len(layers)
    if not 2 <= args.keep_layers < total_layers:
        raise ValueError(f"--keep-layers must be between 2 and {total_layers - 1}")

    rows = kataho_data.load_split("val", cap=max(1, math.ceil(args.samples / 50)))
    rows = rows[: args.samples]
    examples = [
        kataho_data.encode(tokenizer, row["messages"], args.max_length) for row in rows
    ]
    print(f"Scoring {total_layers} layers on {len(examples)} validation examples")

    influence = torch.zeros(total_layers, dtype=torch.float64)
    token_count = 0
    with torch.inference_mode():
        for example in examples:
            hidden = model(
                input_ids=torch.tensor([example["input_ids"]]),
                output_hidden_states=True,
            ).hidden_states
            # hidden[i] is the input to layer i; hidden[i + 1] its output (the
            # final entry has the last norm applied, which is fine for ranking).
            for index in range(total_layers):
                cosine = torch.nn.functional.cosine_similarity(
                    hidden[index][0], hidden[index + 1][0], dim=-1
                )
                influence[index] += (1 - cosine).sum().double()
            token_count += len(example["input_ids"])
    influence /= token_count

    removable = sorted(range(1, total_layers - 1), key=lambda i: float(influence[i]))
    remove = set(removable[: total_layers - args.keep_layers])
    keep = [i for i in range(total_layers) if i not in remove]
    for index in range(total_layers):
        mark = "keep" if index in keep else "drop"
        print(f"  layer {index:2d}  influence {influence[index]:.4f}  {mark}")

    loss_before = assistant_loss(model, examples[:64])
    params_before = sum(p.numel() for p in model.parameters())

    model.model.layers = torch.nn.ModuleList(layers[i] for i in keep)
    for new_index, layer in enumerate(model.model.layers):
        layer.self_attn.layer_idx = new_index
    model.config.num_hidden_layers = len(keep)
    if getattr(model.config, "layer_types", None):
        model.config.layer_types = [model.config.layer_types[i] for i in keep]

    loss_after = assistant_loss(model, examples[:64])
    params_after = sum(p.numel() for p in model.parameters())
    print(f"Layers: {total_layers} -> {len(keep)}")
    print(f"Parameters: {params_before / 1e6:.1f}M -> {params_after / 1e6:.1f}M")
    print(
        f"Kataho reply loss before re-training: {loss_before:.3f} -> {loss_after:.3f} "
        "(higher is worse; train.py recovers this)"
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.to(torch.bfloat16).save_pretrained(args.output_dir, max_shard_size="45MB")
    tokenizer.save_pretrained(args.output_dir)
    (args.output_dir / "prune_info.json").write_text(
        json.dumps(
            {
                "source_model": str(args.model),
                "layers_before": total_layers,
                "kept_layers": keep,
                "influence": [round(float(x), 6) for x in influence],
                "params_before": params_before,
                "params_after": params_after,
                "loss_before": loss_before,
                "loss_after_pruning": loss_after,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Saved pruned model to: {args.output_dir}")


if __name__ == "__main__":
    main()
