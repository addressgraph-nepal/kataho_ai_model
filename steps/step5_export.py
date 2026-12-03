#!/usr/bin/env python3
"""STEP 5: convert the trained model to GGUF for the app (any PC with
llama.cpp built; no GPU needed).

  .venv/bin/python steps/step5_export.py --model outputs/3c-kataho/best

Build llama.cpp's tools once first:
  cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
  cmake --build llama.cpp/build -j --target llama-quantize llama-completion

Writes outputs/gguf/kataho-<type>.gguf for each --types and prints the sizes.
Then test the GGUF with step 4 (--gguf ... --kataho): its score must stay
close to the model folder's. Pick the smallest file that does.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import kataho_common as kc

LLAMA_CPP = kc.ROOT / "llama.cpp"
QUANTIZE = LLAMA_CPP / "build/bin/llama-quantize"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=kc.OUTPUTS / "3c-kataho/best")
    parser.add_argument("--output-dir", type=Path, default=kc.OUTPUTS / "gguf")
    parser.add_argument("--name", default="kataho")
    parser.add_argument("--types", nargs="+", default=["Q4_K_M", "Q5_0", "Q8_0"],
                        help="llama-quantize types to produce")
    return parser.parse_args()


def convert(model: Path, outfile: Path) -> None:
    # The trimmed vocabulary has renumbered pieces, so llama.cpp's converter
    # does not recognise its fingerprint. It is SmolLM2's tokenizer (digits
    # split one by one, then byte-level BPE), so tell the converter that.
    pre = json.loads((model / "tokenizer.json").read_text(encoding="utf-8"))["pre_tokenizer"]
    if [step["type"] for step in pre.get("pretokenizers", [pre])] != ["Digits", "ByteLevel"]:
        raise SystemExit(f"{model}: unexpected tokenizer; was it made by step 1?")
    sys.path.insert(0, str(LLAMA_CPP))
    sys.path.insert(1, str(LLAMA_CPP / "gguf-py"))
    import convert_hf_to_gguf
    from conversion import base

    base.TextModel.get_vocab_base_pre = lambda self, tokenizer: "smollm"
    sys.argv = ["convert_hf_to_gguf.py", str(model), "--outfile", str(outfile), "--outtype", "f16"]
    convert_hf_to_gguf.main()


def main() -> None:
    args = parse_args()
    if not QUANTIZE.exists():
        raise SystemExit(f"{QUANTIZE} not found; build llama.cpp first (see --help)")
    if not (args.model / "config.json").exists():
        raise SystemExit(f"{args.model} not found. Finish step 3c first, or pass --model.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    f16 = args.output_dir / f"{args.name}-f16.gguf"
    if f16.exists():
        raise SystemExit(f"{f16} exists; choose another --name or remove it")
    convert(args.model, f16)
    sizes = {"f16": f16.stat().st_size}
    for quant in args.types:
        target = args.output_dir / f"{args.name}-{quant}.gguf"
        subprocess.run([str(QUANTIZE), str(f16), str(target), quant], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        sizes[quant] = target.stat().st_size
    print("\nGGUF sizes:")
    for name, size in sizes.items():
        print(f"  {name:8s} {size / 1e6:7.1f} MB  {args.output_dir / f'{args.name}-{name}.gguf'}")
    print("Next: test them with step 4 (--gguf FILE --kataho).")


if __name__ == "__main__":
    main()
