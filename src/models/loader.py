"""Step 1: Load a base causal language model and tokenizer."""

import logging
from typing import Any, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.utils.helpers import resolve_compute_dtype

logger = logging.getLogger(__name__)


def load_base_model(
    model_name: str,
    quantization_config: Optional[dict[str, Any]] = None,
    device: Optional[torch.device] = None,
    hf_token: Optional[str] = None,
) -> tuple[AutoModelForCausalLM, AutoTokenizer]:
    """Load a pretrained causal LM and its tokenizer.

    When ``quantization_config`` is provided with ``enabled: true``, the model
    is loaded in 4-bit precision using BitsAndBytes and prepared for k-bit
    training (gradient checkpointing, layer-norm casting).

    Args:
        model_name: Hugging Face model ID or local path.
        quantization_config: Optional dict with BitsAndBytes settings.
        device: Target device (used only for non-quantized models).
        hf_token: Optional Hugging Face API token for gated models.

    Returns:
        A ``(model, tokenizer)`` tuple.
    """
    logger.info("Loading tokenizer for %s", model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name, token=hf_token)

    # Ensure the tokenizer has a pad token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        logger.info("Set pad_token to eos_token (%s)", tokenizer.eos_token)

    use_quant = quantization_config is not None and quantization_config.get("enabled", False)

    if use_quant:
        logger.info("Loading model with 4-bit quantization (QLoRA mode)")
        compute_dtype = resolve_compute_dtype(
            quantization_config.get("bnb_4bit_compute_dtype")
        )
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=quantization_config.get("load_in_4bit", True),
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=quantization_config.get(
                "bnb_4bit_use_double_quant", True
            ),
            bnb_4bit_quant_type=quantization_config.get("bnb_4bit_quant_type", "nf4"),
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            token=hf_token,
        )

        # Prepare for quantized training
        from peft import prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=True
        )
        logger.info("Model prepared for k-bit training with gradient checkpointing")
    else:
        logger.info("Loading model in full precision")
        model = AutoModelForCausalLM.from_pretrained(model_name, token=hf_token)
        if device is not None:
            model = model.to(device)

    return model, tokenizer
