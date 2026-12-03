#!/usr/bin/env python3
"""Convert a trained model to GGUF for the app, at several quantization levels.

Uses the llama.cpp folder in this repository. Build its tools once with:
  cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
  cmake --build llama.cpp/build -j --target llama-quantize llama-completion

The trimmed/extended tokenizers have renumbered pieces, so llama.cpp's
converter no longer recognises their fingerprint. This script tells the
converter which splitting rule they use instead of editing llama.cpp: "qwen35"
for models made by extend_nepali.py (Nepali vowel signs stay inside words),
"smollm" for the plain trimmed model.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent
LLAMA_CPP = ROOT / "llama.cpp"
QUANTIZE = LLAMA_CPP / "build/bin/llama-quantize"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "outputs/kataho-student/best")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/gguf")
    parser.add_argument("--name", default="kataho")
    parser.add_argument("--types", nargs="+", default=["Q8_0", "Q5_0", "Q4_0", "Q4_K_M"],
                        help="llama-quantize types to produce")
    return parser.parse_args()


def splitting_rule(model: Path) -> str:
    pre = json.loads((model / "tokenizer.json").read_text(encoding="utf-8"))["pre_tokenizer"]
    steps = pre.get("pretokenizers", [pre])
    if any(step.get("type") == "Split" and "\\p{M}" in step["pattern"].get("Regex", "")
           for step in steps):
        return "qwen35"
    if [step["type"] for step in steps] == ["Digits", "ByteLevel"]:
        return "smollm"
    raise ValueError(f"Unknown splitting rule in {model / 'tokenizer.json'}")


def convert(model: Path, outfile: Path) -> None:
    sys.path.insert(0, str(LLAMA_CPP))
    sys.path.insert(1, str(LLAMA_CPP / "gguf-py"))
    import convert_hf_to_gguf
    from conversion import base

    rule = splitting_rule(model)
    print(f"Splitting rule: {rule}", flush=True)
    base.TextModel.get_vocab_base_pre = lambda self, tokenizer: rule
    sys.argv = ["convert_hf_to_gguf.py", str(model), "--outfile", str(outfile), "--outtype", "f16"]
    convert_hf_to_gguf.main()


def main() -> None:
    args = parse_args()
    if not QUANTIZE.exists():
        raise FileNotFoundError(f"{QUANTIZE} not found; build llama.cpp first (see --help)")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    f16 = args.output_dir / f"{args.name}-f16.gguf"
    if f16.exists():
        raise FileExistsError(f"{f16} exists; choose another --name or --output-dir")
    convert(args.model, f16)

    sizes = {"f16": f16.stat().st_size}
    for quant in args.types:
        target = args.output_dir / f"{args.name}-{quant}.gguf"
        subprocess.run([str(QUANTIZE), str(f16), str(target), quant], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        sizes[quant] = target.stat().st_size
    print("\nGGUF sizes:")
    for name, size in sizes.items():
        print(f"  {name:8s} {size / 1e6:7.1f} MB")


if __name__ == "__main__":
    main()
