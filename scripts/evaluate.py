#!/usr/bin/env python3
"""Generate text with a fine-tuned LoRA adapter to verify training quality.

Usage:
    python scripts/evaluate.py --base_model facebook/opt-350m --adapter_path ./outputs
    python scripts/evaluate.py --help
"""

import argparse
import logging
import os
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.utils.helpers import get_device

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--base_model",
        type=str,
        required=True,
        help="Hugging Face model ID of the base model",
    )
    parser.add_argument(
        "--adapter_path",
        type=str,
        required=True,
        help="Path to the saved LoRA adapter directory",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n### Instruction:\nExplain what LoRA is in one sentence.\n\n### Response:\n",
        help="Text prompt for generation",
    )
    parser.add_argument("--max_new_tokens", type=int, default=128, help="Max tokens to generate")
    parser.add_argument("--device", type=str, default="auto", help="Compute device")
    args = parser.parse_args()

    device = get_device(args.device)
    hf_token = os.getenv("HF_TOKEN")

    # Load base model and tokenizer
    logger.info("Loading base model: %s", args.base_model)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, token=hf_token)
    model = AutoModelForCausalLM.from_pretrained(args.base_model, token=hf_token)

    # Load the adapter on top
    logger.info("Loading adapter from: %s", args.adapter_path)
    model = PeftModel.from_pretrained(model, args.adapter_path)
    model = model.to(device)
    model.eval()

    # Generate
    logger.info("Generating text...")
    inputs = tokenizer(args.prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
        )

    generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print("\n" + "=" * 60)
    print("GENERATED TEXT")
    print("=" * 60)
    print(generated)
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
