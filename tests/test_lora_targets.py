"""Tests for model-based Qwen3.5 LoRA target-module discovery."""

import pytest
import torch.nn as nn

from medqa_project.model.inspect_modules import (
    CANDIDATE_TARGET_MODULES,
    LoRATargetInspectionError,
    inspect_lora_targets,
)


class DummyQwenTextAndVisionModel(nn.Module):
    def __init__(self, omit=None):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList()
        self.visual = nn.Module()
        self.visual.blocks = nn.ModuleList()

        layer0 = nn.Module()
        layer0.self_attn = nn.Module()
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            if name != omit:
                setattr(layer0.self_attn, name, nn.Linear(4, 4, bias=False))

        layer1 = nn.Module()
        layer1.linear_attn = nn.Module()
        for name in ("in_proj_qkv", "in_proj_z", "out_proj"):
            if f"linear_attn.{name}" != omit:
                setattr(
                    layer1.linear_attn,
                    name,
                    nn.Linear(4, 4, bias=False),
                )
        self.model.layers.extend([layer0, layer1])

        visual_block = nn.Module()
        visual_block.attn = nn.Module()
        visual_block.attn.q_proj = nn.Linear(4, 4, bias=False)
        self.visual.blocks.append(visual_block)


def test_all_required_target_suffixes_are_matched():
    report = inspect_lora_targets(DummyQwenTextAndVisionModel())
    assert set(report.matched_modules_by_suffix) == set(CANDIDATE_TARGET_MODULES)
    assert all(report.matched_modules_by_suffix.values())
    assert set(report.target_modules) == {
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.k_proj",
        "model.layers.0.self_attn.v_proj",
        "model.layers.0.self_attn.o_proj",
        "model.layers.1.linear_attn.in_proj_qkv",
        "model.layers.1.linear_attn.in_proj_z",
        "model.layers.1.linear_attn.out_proj",
    }


def test_missing_gated_deltanet_target_is_detected():
    model = DummyQwenTextAndVisionModel(omit="linear_attn.in_proj_z")
    with pytest.raises(LoRATargetInspectionError, match="linear_attn.in_proj_z"):
        inspect_lora_targets(model)


def test_missing_standard_attention_target_is_detected():
    model = DummyQwenTextAndVisionModel(omit="v_proj")
    with pytest.raises(LoRATargetInspectionError, match="v_proj"):
        inspect_lora_targets(model)


def test_visual_encoder_modules_are_excluded():
    report = inspect_lora_targets(DummyQwenTextAndVisionModel())
    assert report.excluded_visual_modules == ["visual.blocks.0.attn.q_proj"]
    assert all("visual" not in name.lower() for name in report.target_modules)


def test_optional_incomplete_inspection_returns_missing_suffixes():
    model = DummyQwenTextAndVisionModel(omit="k_proj")
    report = inspect_lora_targets(model, require_all=False)
    assert "k_proj" in report.missing_suffixes
