"""Step 4: Load and tokenize a dataset for causal language modeling."""

import logging
from typing import Any, Optional

from datasets import load_dataset, DatasetDict
from transformers import AutoTokenizer, DataCollatorForLanguageModeling

logger = logging.getLogger(__name__)


def load_and_tokenize_dataset(
    dataset_name: str,
    tokenizer: AutoTokenizer,
    max_seq_length: int = 512,
    text_column: str = "text",
    val_split_ratio: float = 0.05,
) -> tuple[DatasetDict, DataCollatorForLanguageModeling]:
    """Load a dataset from the Hub, tokenize it, and prepare a data collator.

    For causal LM training the labels are set to a copy of ``input_ids`` so the
    model learns to predict the next token.

    Args:
        dataset_name: Hugging Face dataset identifier or local path.
        tokenizer: The tokenizer matching the base model.
        max_seq_length: Maximum number of tokens per example.
        text_column: Name of the text column in the dataset.
        val_split_ratio: Fraction of training data used for validation when
            the dataset has no predefined validation split.

    Returns:
        A ``(tokenized_datasets, data_collator)`` tuple.
    """
    logger.info("Loading dataset: %s", dataset_name)
    dataset = load_dataset(dataset_name)

    # Determine available splits
    if "train" not in dataset:
        raise ValueError(f"Dataset {dataset_name} does not contain a 'train' split")

    # Create a validation split if one doesn't exist
    has_eval = any(k in dataset for k in ("validation", "test"))
    if not has_eval:
        logger.info(
            "No validation/test split found — creating one with %.0f%% of training data",
            val_split_ratio * 100,
        )
        split = dataset["train"].train_test_split(test_size=val_split_ratio, seed=42)
        dataset = DatasetDict({"train": split["train"], "test": split["test"]})

    eval_key = "test" if "test" in dataset else "validation"

    def tokenize_fn(examples: dict[str, Any]) -> dict[str, Any]:
        tokens = tokenizer(
            examples[text_column],
            padding="max_length",
            truncation=True,
            max_length=max_seq_length,
        )
        # For causal LM, labels = input_ids (next-token prediction)
        tokens["labels"] = tokens["input_ids"].copy()
        return tokens

    logger.info("Tokenizing dataset (max_seq_length=%d)", max_seq_length)
    tokenized = dataset.map(
        tokenize_fn,
        batched=True,
        remove_columns=dataset["train"].column_names,
        desc="Tokenizing",
    )

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    logger.info(
        "Dataset ready — train: %d examples, eval (%s): %d examples",
        len(tokenized["train"]),
        eval_key,
        len(tokenized[eval_key]),
    )
    return tokenized, data_collator
