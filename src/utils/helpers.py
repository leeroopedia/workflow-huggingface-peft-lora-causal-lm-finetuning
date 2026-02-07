"""Shared helper functions."""

import logging
from typing import Optional

import torch
from torch.nn import Module

logger = logging.getLogger(__name__)


def get_device(requested: str = "auto") -> torch.device:
    """Resolve the compute device.

    Args:
        requested: ``"auto"`` to pick the best available accelerator,
            or an explicit device string like ``"cuda"``, ``"cpu"``.

    Returns:
        A :class:`torch.device`.
    """
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(requested)


def print_trainable_parameters(model: Module) -> None:
    """Log the number of trainable vs. total parameters.

    Args:
        model: Any PyTorch module (typically a PeftModel).
    """
    trainable = 0
    total = 0
    for param in model.parameters():
        total += param.numel()
        if param.requires_grad:
            trainable += param.numel()
    pct = 100.0 * trainable / total if total > 0 else 0.0
    logger.info(
        "Trainable params: %s  |  Total params: %s  |  Trainable%%: %.4f",
        f"{trainable:,}",
        f"{total:,}",
        pct,
    )


def resolve_compute_dtype(dtype_str: Optional[str]) -> torch.dtype:
    """Map a string dtype name to a :class:`torch.dtype`.

    Args:
        dtype_str: One of ``"float16"``, ``"bfloat16"``, ``"float32"``,
            or ``None`` (defaults to ``bfloat16`` if supported, else ``float16``).

    Returns:
        The corresponding :class:`torch.dtype`.
    """
    mapping = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    if dtype_str is None:
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    if dtype_str not in mapping:
        raise ValueError(f"Unsupported dtype: {dtype_str}. Choose from {list(mapping)}")
    return mapping[dtype_str]
