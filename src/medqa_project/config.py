"""Configuration loading and validation utilities."""

from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised when a project configuration is invalid."""


def validate_config(config: dict[str, Any]) -> None:
    """Validate common configuration fields."""

    if not isinstance(config, dict):
        raise ConfigError("Configuration must be a YAML mapping.")

    if "seed" in config:
        seed = config["seed"]
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ConfigError("seed must be a non-negative integer.")

    if "model_id" in config:
        if not isinstance(config["model_id"], str) or not config["model_id"].strip():
            raise ConfigError("model_id must be a non-empty string.")

    if "learning_rate" in config:
        lr = config["learning_rate"]
        if isinstance(lr, bool) or not isinstance(lr, (int, float)) or lr <= 0:
            raise ConfigError("learning_rate must be greater than zero.")

    if "num_train_epochs" in config:
        epochs = config["num_train_epochs"]
        if isinstance(epochs, bool) or not isinstance(epochs, (int, float)) or epochs <= 0:
            raise ConfigError("num_train_epochs must be greater than zero.")

    for field in (
        "per_device_train_batch_size",
        "gradient_accumulation_steps",
        "max_sequence_length",
        "max_prompt_length",
        "max_completion_length",
    ):
        if field in config:
            value = config[field]
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ConfigError(f"{field} must be a positive integer.")

    for field in ("fp16", "bf16"):
        if field in config and not isinstance(config[field], bool):
            raise ConfigError(f"{field} must be a boolean.")

    if config.get("fp16") is True and config.get("bf16") is True:
        raise ConfigError("fp16 and bf16 cannot both be enabled.")

    if "lora_r" in config:
        if not isinstance(config["lora_r"], int) or config["lora_r"] <= 0:
            raise ConfigError("lora_r must be a positive integer.")

    if "lora_alpha" in config:
        if not isinstance(config["lora_alpha"], int) or config["lora_alpha"] <= 0:
            raise ConfigError("lora_alpha must be a positive integer.")

    if "lora_dropout" in config:
        dropout = config["lora_dropout"]
        if (
            isinstance(dropout, bool)
            or not isinstance(dropout, (int, float))
            or not 0 <= dropout < 1
        ):
            raise ConfigError("lora_dropout must be between 0 and 1.")


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load and validate a YAML configuration file."""

    path = Path(config_path)

    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    if not path.is_file():
        raise ConfigError(f"Configuration path is not a file: {path}")

    try:
        with path.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML configuration: {exc}") from exc

    if not isinstance(config, dict):
        raise ConfigError("Configuration file must contain a YAML mapping.")

    validate_config(config)

    return config
