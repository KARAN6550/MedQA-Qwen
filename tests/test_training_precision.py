"""Tests for the Qwen3.5 Trainer precision policy."""

from pathlib import Path

import pytest
import yaml

from medqa_project.model.peft import (
    AdapterConfigurationError,
    validate_lora_config,
)
from medqa_project.training.precision import trainer_fp16_enabled


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_trainer_amp_is_disabled_by_default():
    assert trainer_fp16_enabled({}) is False


def test_trainer_amp_explicitly_disabled_is_accepted():
    assert trainer_fp16_enabled({"fp16": False}) is False


def test_trainer_amp_cannot_be_reenabled():
    with pytest.raises(ValueError, match="must remain disabled"):
        trainer_fp16_enabled({"fp16": True})


def test_trainer_amp_setting_must_be_boolean():
    with pytest.raises(ValueError, match="must be a boolean"):
        trainer_fp16_enabled({"fp16": "false"})


def test_lora_validation_rejects_trainer_amp():
    config = {
        "lora_r": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.05,
        "fp16": True,
        "bf16": False,
    }
    with pytest.raises(AdapterConfigurationError, match="must remain disabled"):
        validate_lora_config(config)


@pytest.mark.parametrize(
    "config_name",
    [
        "sft_rank8.yaml",
        "sft_rank16.yaml",
        "sft_data_ablation.yaml",
        "dpo.yaml",
    ],
)
def test_training_configs_disable_trainer_amp(config_name):
    config_path = PROJECT_ROOT / "configs" / config_name
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert config["fp16"] is False
    assert config["bf16"] is False


@pytest.mark.parametrize(
    "config_name",
    ["sft_rank8.yaml", "sft_rank16.yaml", "sft_data_ablation.yaml"],
)
def test_sft_configs_keep_gradient_checkpointing(config_name):
    config_path = PROJECT_ROOT / "configs" / config_name
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert config["gradient_checkpointing"] is True


def test_model_quantization_compute_remains_fp16():
    model_config = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "model.yaml").read_text(encoding="utf-8")
    )
    assert model_config["load_in_4bit"] is True
    assert model_config["compute_dtype"] == "float16"
    assert "fp16" not in model_config  # Trainer AMP belongs to SFT/DPO configs.
