#!/usr/bin/env python3
"""Merge a LoRA adapter into the base model and save the full merged weights.

Usage:
    python scripts/export.py --base_model facebook/opt-350m --adapter_path ./outputs --merged_output ./merged_model
    python scripts/export.py --help
"""

import argparse
import logging
import os
import sys

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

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
        "--merged_output",
        type=str,
        required=True,
        help="Directory to save the merged model",
    )
    args = parser.parse_args()

    hf_token = os.getenv("HF_TOKEN")

    # Load base model
    logger.info("Loading base model: %s", args.base_model)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, token=hf_token)
    model = AutoModelForCausalLM.from_pretrained(args.base_model, token=hf_token)

    # Load adapter
    logger.info("Loading adapter from: %s", args.adapter_path)
    model = PeftModel.from_pretrained(model, args.adapter_path)

    # Merge adapter weights into base model and unload adapter layers
    logger.info("Merging adapter weights into base model...")
    model = model.merge_and_unload()

    # Save merged model
    logger.info("Saving merged model to: %s", args.merged_output)
    os.makedirs(args.merged_output, exist_ok=True)
    model.save_pretrained(args.merged_output)
    tokenizer.save_pretrained(args.merged_output)

    logger.info("Export complete! Merged model saved to %s", args.merged_output)


if __name__ == "__main__":
    main()
