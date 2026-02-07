"""Steps 2–3: Configure and apply a LoRA adapter."""

import logging
from typing import Any, Optional

from peft import LoraConfig, TaskType, get_peft_model, PeftModel

from src.utils.helpers import print_trainable_parameters

logger = logging.getLogger(__name__)


def create_lora_config(lora_cfg: dict[str, Any]) -> LoraConfig:
    """Build a :class:`LoraConfig` from a configuration dict.

    Args:
        lora_cfg: Dict with keys ``r``, ``alpha``, ``dropout``, ``bias``,
            ``target_modules``, and optionally ``use_dora``.

    Returns:
        A validated :class:`LoraConfig` instance.
    """
    config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["alpha"],
        lora_dropout=lora_cfg.get("dropout", 0.0),
        bias=lora_cfg.get("bias", "none"),
        target_modules=lora_cfg.get("target_modules"),
        use_dora=lora_cfg.get("use_dora", False),
        task_type=TaskType.CAUSAL_LM,
    )
    logger.info(
        "LoRA config — rank=%d, alpha=%d, dropout=%.2f, dora=%s, targets=%s",
        config.r,
        config.lora_alpha,
        config.lora_dropout,
        config.use_dora,
        config.target_modules,
    )
    return config


def apply_adapter(model: Any, lora_config: LoraConfig) -> PeftModel:
    """Wrap the base model with the LoRA adapter.

    This injects trainable low-rank matrices into the target modules while
    freezing all original parameters.

    Args:
        model: A pretrained ``AutoModelForCausalLM``.
        lora_config: The LoRA configuration from :func:`create_lora_config`.

    Returns:
        A :class:`PeftModel` with the adapter applied.
    """
    logger.info("Applying LoRA adapter to model")
    peft_model = get_peft_model(model, lora_config)
    print_trainable_parameters(peft_model)
    return peft_model
