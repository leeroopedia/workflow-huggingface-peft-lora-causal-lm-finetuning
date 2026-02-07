"""Step 5: Configure and run training with the Hugging Face Trainer."""

import logging
from typing import Any

import torch
from datasets import DatasetDict
from transformers import (
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

from peft import PeftModel

logger = logging.getLogger(__name__)


def build_trainer(
    model: PeftModel,
    tokenized_datasets: DatasetDict,
    data_collator: DataCollatorForLanguageModeling,
    training_cfg: dict[str, Any],
    output_dir: str,
) -> Trainer:
    """Build a Hugging Face :class:`Trainer` from the config.

    Args:
        model: The PEFT-wrapped model.
        tokenized_datasets: Dict with ``"train"`` and ``"test"``/``"validation"`` splits.
        data_collator: Language modeling data collator.
        training_cfg: Training hyperparameters from the YAML config.
        output_dir: Directory for checkpoints and logs.

    Returns:
        A configured :class:`Trainer` instance (not yet started).
    """
    eval_key = "test" if "test" in tokenized_datasets else "validation"

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=training_cfg.get("num_epochs", 1),
        per_device_train_batch_size=training_cfg.get("per_device_train_batch_size", 4),
        per_device_eval_batch_size=training_cfg.get("per_device_eval_batch_size", 4),
        gradient_accumulation_steps=training_cfg.get("gradient_accumulation_steps", 4),
        learning_rate=training_cfg.get("learning_rate", 3e-4),
        weight_decay=training_cfg.get("weight_decay", 0.01),
        warmup_steps=training_cfg.get("warmup_steps", 100),
        fp16=training_cfg.get("fp16", False),
        bf16=training_cfg.get("bf16", False),
        logging_dir=f"{output_dir}/logs",
        logging_steps=training_cfg.get("logging_steps", 10),
        save_steps=training_cfg.get("save_steps", 200),
        save_total_limit=training_cfg.get("save_total_limit", 2),
        eval_strategy=training_cfg.get("eval_strategy", "steps"),
        eval_steps=training_cfg.get("eval_steps", 200),
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets[eval_key],
        data_collator=data_collator,
    )

    logger.info("Trainer built — output_dir=%s", output_dir)
    return trainer


def run_training(trainer: Trainer) -> None:
    """Execute training and log summary metrics.

    Args:
        trainer: A :class:`Trainer` instance from :func:`build_trainer`.
    """
    logger.info("Starting training...")

    # Free GPU cache before training
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    train_result = trainer.train()
    metrics = train_result.metrics

    logger.info("Training complete — loss=%.4f", metrics.get("train_loss", float("nan")))
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
