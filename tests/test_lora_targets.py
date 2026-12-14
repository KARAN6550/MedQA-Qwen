
"""Tests for Qwen3.5 LoRA target-module discovery."""

import pytest

from medqa_project.model.inspect_modules import (
    find_lora_target_matches,
    validate_lora_target_matches,
)


REQUIRED_TARGET_SUFFIXES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_z",
    "linear_attn.out_proj",
]


@pytest.fixture
def mock_module_names():
    """Simulate text and visual model module paths."""

    return [
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.k_proj",
        "model.layers.0.self_attn.v_proj",
        "model.layers.0.self_attn.o_proj",
        "model.layers.1.linear_attn.in_proj_qkv",
        "model.layers.1.linear_attn.in_proj_z",
        "model.layers.1.linear_attn.out_proj",
        "visual.blocks.0.attn.q_proj",
        "visual.blocks.0.attn.k_proj",
    ]


def test_all_required_target_suffixes_are_matched(mock_module_names):
    matches = find_lora_target_matches(
        mock_module_names,
        REQUIRED_TARGET_SUFFIXES,
    )

    assert set(matches.keys()) == set(REQUIRED_TARGET_SUFFIXES)

    for suffix in REQUIRED_TARGET_SUFFIXES:
        assert matches[suffix], (
            f"No module matched required target suffix: {suffix}"
        )


def test_missing_gated_deltanet_target_is_detected(mock_module_names):
    incomplete_modules = [
        name
        for name in mock_module_names
        if not name.endswith("linear_attn.in_proj_z")
    ]

    matches = find_lora_target_matches(
        incomplete_modules,
        REQUIRED_TARGET_SUFFIXES,
    )

    with pytest.raises((ValueError, AssertionError)):
        validate_lora_target_matches(
            matches,
            REQUIRED_TARGET_SUFFIXES,
        )


def test_missing_standard_attention_target_is_detected(mock_module_names):
    incomplete_modules = [
        name
        for name in mock_module_names
        if not name.endswith("self_attn.v_proj")
    ]

    matches = find_lora_target_matches(
        incomplete_modules,
        REQUIRED_TARGET_SUFFIXES,
    )

    with pytest.raises((ValueError, AssertionError)):
        validate_lora_target_matches(
            matches,
            REQUIRED_TARGET_SUFFIXES,
        )


def test_visual_encoder_modules_are_excluded(mock_module_names):
    matches = find_lora_target_matches(
        mock_module_names,
        REQUIRED_TARGET_SUFFIXES,
    )

    matched_names = [
        module_name
        for module_names in matches.values()
        for module_name in module_names
    ]

    assert all(
        "visual" not in name.lower()
        and "vision" not in name.lower()
        for name in matched_names
    )


def test_unmatched_optional_module_does_not_silently_pass():
    module_names = [
        "model.layers.0.self_attn.q_proj",
    ]

    matches = find_lora_target_matches(
        module_names,
        REQUIRED_TARGET_SUFFIXES,
    )

    with pytest.raises((ValueError, AssertionError)):
        validate_lora_target_matches(
            matches,
            REQUIRED_TARGET_SUFFIXES,
        )
