"""PEFT and QLoRA adapter configuration for Qwen3.5-2B."""

from collections.abc import Mapping
from typing import Any

import torch
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
)

from medqa_project.training.precision import trainer_fp16_enabled

from .inspect_modules import (
    LoRATargetInspectionError,
    LoRATargetReport,
    is_visual_module,
)


class AdapterConfigurationError(RuntimeError):
    """Raised when LoRA adapter configuration fails."""


def validate_lora_config(config: Mapping[str, Any]) -> None:
    """Validate the LoRA configuration."""

    for field in ("lora_r", "lora_alpha"):
        value = config.get(field)

        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value <= 0
        ):
            raise AdapterConfigurationError(
                f"{field} must be a positive integer."
            )

    dropout = config.get("lora_dropout", 0.05)

    if (
        isinstance(dropout, bool)
        or not isinstance(dropout, (int, float))
        or not 0 <= dropout < 1
    ):
        raise AdapterConfigurationError(
            "lora_dropout must be between 0 and 1."
        )

    try:
        trainer_fp16_enabled(config)
    except ValueError as exc:
        raise AdapterConfigurationError(str(exc)) from exc

    if config.get("bf16", False):
        raise AdapterConfigurationError(
            "BF16 must remain disabled for the initial T4 experiment."
        )


def count_trainable_parameters(model: Any) -> dict[str, int]:
    """Calculate total and trainable model parameters."""

    trainable_params = 0
    total_params = 0

    for parameter in model.parameters():
        parameter_count = parameter.numel()
        total_params += parameter_count

        if parameter.requires_grad:
            trainable_params += parameter_count

    percentage = (
        100 * trainable_params / total_params
        if total_params
        else 0.0
    )

    return {
        "trainable_parameters": trainable_params,
        "total_parameters": total_params,
        "trainable_percentage": round(percentage, 6),
    }


def attach_lora_adapter(
    model: Any,
    target_report: LoRATargetReport,
    config: Mapping[str, Any],
    gradient_checkpointing: bool = True,
) -> Any:
    """Prepare the quantized model and attach verified LoRA adapters."""

    validate_lora_config(config)

    if not isinstance(target_report, LoRATargetReport):
        raise AdapterConfigurationError(
            "A valid LoRA target inspection report is required."
        )

    if target_report.missing_suffixes:
        raise LoRATargetInspectionError(
            f"Missing LoRA target modules: "
            f"{target_report.missing_suffixes}"
        )

    target_modules = sorted(set(target_report.target_modules))

    if not target_modules:
        raise AdapterConfigurationError(
            "No verified LoRA target modules were provided."
        )

    if any(is_visual_module(name) for name in target_modules):
        raise AdapterConfigurationError(
            "Visual encoder modules cannot be LoRA targets."
        )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required for the configured QLoRA workflow."
        )

    if not getattr(model, "is_loaded_in_4bit", False):
        raise AdapterConfigurationError(
            "Model is not verified as 4-bit quantized. "
            "Load it using the configured BitsAndBytesConfig first."
        )

    print("Preparing model for QLoRA training...")

    model.config.use_cache = False

    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=gradient_checkpointing,
    )

    lora_config = LoraConfig(
        r=config["lora_r"],
        lora_alpha=config["lora_alpha"],
        lora_dropout=config.get("lora_dropout", 0.05),
        target_modules=target_modules,
        bias="none",
        inference_mode=False,
        task_type=None,
    )

    print("Attaching LoRA adapters...")

    model = get_peft_model(
        model,
        lora_config,
    )

    # Verify that adapters were injected into every intended target.
    trainable_names = [
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]

    if not trainable_names:
        raise AdapterConfigurationError(
            "No trainable adapter parameters were created."
        )

    unexpected_trainable = [
        name
        for name in trainable_names
        if "lora_" not in name
    ]

    if unexpected_trainable:
        raise AdapterConfigurationError(
            "Unexpected non-adapter trainable parameters detected: "
            f"{unexpected_trainable[:10]}"
        )

    missing_injections = []

    for target in target_modules:
        injected = any(
            target in name and ".lora_" in name
            for name in trainable_names
        )

        if not injected:
            missing_injections.append(target)

    if missing_injections:
        raise AdapterConfigurationError(
            "PEFT failed to inject adapters into some intended modules: "
            f"{missing_injections}"
        )

    # Explicitly ensure no visual encoder parameters are trainable.
    visual_trainable = [
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and is_visual_module(name)
    ]

    if visual_trainable:
        raise AdapterConfigurationError(
            "Visual encoder parameters unexpectedly became trainable."
        )

    parameter_stats = count_trainable_parameters(model)

    print("\n========== QLoRA CONFIGURATION ==========")
    print(f"LoRA rank: {config['lora_r']}")
    print(f"LoRA alpha: {config['lora_alpha']}")
    print(f"LoRA dropout: {config.get('lora_dropout', 0.05)}")
    print(f"Verified target modules: {len(target_modules)}")
    print(f"Trainable parameters: {parameter_stats['trainable_parameters']:,}")
    print(f"Total parameters: {parameter_stats['total_parameters']:,}")
    print(f"Trainable percentage: {parameter_stats['trainable_percentage']}%")
    print("Visual encoder trainable parameters: 0")
    print("========================================\n")

    return model


def prepare_lora_model(
    model: Any,
    config: Mapping[str, Any],
    gradient_checkpointing: bool | None = None,
) -> tuple[Any, Any]:
    """Inspect actual text-side modules, then attach the verified LoRA adapter."""
    from .inspect_modules import (
        inspect_lora_targets,
        print_lora_target_report,
    )

    report = inspect_lora_targets(model, require_all=True)
    print_lora_target_report(report)
    if gradient_checkpointing is None:
        gradient_checkpointing = bool(
            config.get("gradient_checkpointing", True)
        )

    adapted_model = attach_lora_adapter(
        model=model,
        target_report=report,
        config=config,
        gradient_checkpointing=gradient_checkpointing,
    )
    return adapted_model, report
