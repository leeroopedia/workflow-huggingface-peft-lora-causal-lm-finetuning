"""Configuration loading and validation."""

from pathlib import Path
from typing import Any

import yaml


def load_config(config_path: str) -> dict[str, Any]:
    """Load a YAML configuration file and return it as a dictionary.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If the config file does not exist.
        yaml.YAMLError: If the file contains invalid YAML.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(path, "r") as f:
        config = yaml.safe_load(f)

    _validate_config(config)
    return config


def _validate_config(config: dict[str, Any]) -> None:
    """Check that required top-level keys are present."""
    required_keys = ["base_model", "lora", "training", "output_dir"]
    missing = [k for k in required_keys if k not in config]
    if missing:
        raise ValueError(f"Missing required config keys: {missing}")

    lora = config["lora"]
    if lora.get("r", 0) <= 0:
        raise ValueError("lora.r must be a positive integer")
    if lora.get("alpha", 0) <= 0:
        raise ValueError("lora.alpha must be a positive integer")
