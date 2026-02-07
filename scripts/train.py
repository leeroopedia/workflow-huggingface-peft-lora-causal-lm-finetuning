#!/usr/bin/env python3
"""Fine-tune a causal language model using LoRA/DoRA with optional 4-bit quantization.

Usage:
    python scripts/train.py --config config/default.yaml
    python scripts/train.py --config config/qlora_llama.yaml
    python scripts/train.py --help
"""

import argparse
import logging
import os
import sys

# Allow imports from repo root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.utils.config import load_config
from src.utils.helpers import get_device
from src.models.loader import load_base_model
from src.models.adapter import create_lora_config, apply_adapter
from src.data.dataset import load_and_tokenize_dataset
from src.training.trainer import build_trainer, run_training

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
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to the YAML configuration file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help='Compute device: "auto", "cuda", "cpu" (default: auto)',
    )
    args = parser.parse_args()

    # ── Load configuration ──────────────────────────────────────────────
    config = load_config(args.config)
    device = get_device(args.device)
    logger.info("Device: %s", device)

    hf_token = os.getenv("HF_TOKEN")

    # ── Step 1: Load base model and tokenizer ───────────────────────────
    logger.info("Step 1/6: Loading base model and tokenizer")
    model, tokenizer = load_base_model(
        model_name=config["base_model"],
        quantization_config=config.get("quantization"),
        device=device,
        hf_token=hf_token,
    )

    # ── Step 2: Configure LoRA adapter ──────────────────────────────────
    logger.info("Step 2/6: Configuring LoRA adapter")
    lora_config = create_lora_config(config["lora"])

    # ── Step 3: Apply adapter to model ──────────────────────────────────
    logger.info("Step 3/6: Applying adapter to model")
    model = apply_adapter(model, lora_config)

    # ── Step 4: Prepare dataset ─────────────────────────────────────────
    logger.info("Step 4/6: Preparing dataset")
    tokenized_datasets, data_collator = load_and_tokenize_dataset(
        dataset_name=config.get("dataset_name", "timdettmers/openassistant-guanaco"),
        tokenizer=tokenizer,
        max_seq_length=config["training"].get("max_seq_length", 512),
        text_column=config.get("text_column", "text"),
    )

    # ── Step 5: Train the adapter ───────────────────────────────────────
    logger.info("Step 5/6: Training the adapter")
    trainer = build_trainer(
        model=model,
        tokenized_datasets=tokenized_datasets,
        data_collator=data_collator,
        training_cfg=config["training"],
        output_dir=config["output_dir"],
    )
    run_training(trainer)

    # ── Step 6: Save adapter weights ────────────────────────────────────
    logger.info("Step 6/6: Saving adapter weights")
    output_dir = config["output_dir"]
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    logger.info("Adapter saved to %s", output_dir)

    logger.info("Fine-tuning complete!")


if __name__ == "__main__":
    main()
