#!/usr/bin/env python3
"""Interactive terminal chatbot using a trained Kataho LoRA adapter."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_ADAPTER = Path(__file__).parent / "outputs" / "smoke"
DEFAULT_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
SYSTEM_PROMPT = (
    "You are Kataho, a helpful assistant. Reply in the same language as the user, "
    "including Nepali or English. Keep answers clear, concise, and factual."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not (args.adapter / "adapter_config.json").is_file():
        raise FileNotFoundError(
            f"No LoRA adapter found in {args.adapter}. Train an adapter first "
            "or pass its directory with --adapter."
        )
    if args.max_new_tokens < 1:
        raise ValueError("--max-new-tokens must be positive")

    print(f"Loading tokenizer from {args.adapter}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.adapter)
    print(f"Loading base model {args.model}...", flush=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.float32,
        low_cpu_mem_usage=True,
    )
    model = PeftModel.from_pretrained(base_model, args.adapter)
    model.eval()

    history: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    print("Chat ready. Type /reset to clear history or /quit to exit.\n")

    while True:
        try:
            user_text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break
        if not user_text:
            continue
        if user_text.lower() in {"/quit", "/exit"}:
            print("Goodbye.")
            break
        if user_text.lower() == "/reset":
            history = [{"role": "system", "content": SYSTEM_PROMPT}]
            print("Conversation cleared.\n")
            continue

        history.append({"role": "user", "content": user_text})
        # Bound prompt growth while preserving the system instruction and recent turns.
        messages = [history[0], *history[1:][-8:]]
        encoded = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
        input_ids = encoded["input_ids"]
        with torch.inference_mode():
            output = model.generate(
                input_ids=input_ids,
                attention_mask=encoded.get("attention_mask"),
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.1,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        answer = tokenizer.decode(
            output[0, input_ids.shape[1] :], skip_special_tokens=True
        ).strip()
        if not answer:
            answer = "I couldn't form a reply. Please try asking another way."
        print(f"Kataho: {answer}\n")
        history.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
