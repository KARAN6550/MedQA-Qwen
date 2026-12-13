"""Inspect Qwen3.5 modules and identify verified LoRA targets."""

from dataclasses import asdict, dataclass
from typing import Any


CANDIDATE_TARGET_MODULES = [
    # Standard attention
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",

    # Gated DeltaNet / linear attention
    "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_z",
    "linear_attn.out_proj",
]

VISION_PATH_MARKERS = (
    "vision",
    "visual",
    "image_encoder",
    "vision_tower",
)


class LoRATargetInspectionError(RuntimeError):
    """Raised when expected LoRA modules cannot be located."""


@dataclass
class LoRATargetReport:
    """Results of model LoRA target inspection."""

    candidate_suffixes: list[str]
    matched_modules_by_suffix: dict[str, list[str]]
    target_modules: list[str]
    missing_suffixes: list[str]
    excluded_visual_modules: list[str]
    module_types: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        """Return the inspection report as a dictionary."""

        return asdict(self)


def is_visual_module(module_name: str) -> bool:
    """Determine whether a module belongs to the visual encoder."""

    normalized = module_name.lower()

    return any(
        marker in normalized
        for marker in VISION_PATH_MARKERS
    )


def inspect_lora_targets(
    model: Any,
    target_suffixes: list[str] | None = None,
    require_all: bool = True,
) -> LoRATargetReport:
    """Inspect actual model modules and identify intended LoRA targets."""

    if target_suffixes is None:
        target_suffixes = CANDIDATE_TARGET_MODULES.copy()

    if not target_suffixes:
        raise ValueError("target_suffixes cannot be empty.")

    if not hasattr(model, "named_modules"):
        raise TypeError("Model must expose named_modules().")

    matched = {
        suffix: []
        for suffix in target_suffixes
    }

    excluded_visual = []
    module_types = {}

    for module_name, module in model.named_modules():

        if not module_name:
            continue

        matching_suffixes = [
            suffix
            for suffix in target_suffixes
            if (
                module_name == suffix
                or module_name.endswith("." + suffix)
            )
        ]

        if not matching_suffixes:
            continue

        # Never include visual encoder modules.
        if is_visual_module(module_name):
            excluded_visual.append(module_name)
            continue

        for suffix in matching_suffixes:
            matched[suffix].append(module_name)
            module_types[module_name] = type(module).__name__

    missing = [
        suffix
        for suffix, modules in matched.items()
        if not modules
    ]

    actual_targets = sorted({
        module_name
        for modules in matched.values()
        for module_name in modules
    })

    report = LoRATargetReport(
        candidate_suffixes=target_suffixes,
        matched_modules_by_suffix=matched,
        target_modules=actual_targets,
        missing_suffixes=missing,
        excluded_visual_modules=sorted(set(excluded_visual)),
        module_types=module_types,
    )

    if require_all and missing:
        raise LoRATargetInspectionError(
            "Some intended LoRA target suffixes were not found. "
            f"Missing: {missing}. "
            f"Available matches: {matched}"
        )

    if not actual_targets:
        raise LoRATargetInspectionError(
            "No valid text-side LoRA modules were identified."
        )

    return report


def print_lora_target_report(
    report: LoRATargetReport,
) -> None:
    """Print a readable module inspection report."""

    print("\n========== LoRA TARGET INSPECTION ==========")

    for suffix, modules in report.matched_modules_by_suffix.items():
        print(f"\nSuffix: {suffix}")
        print(f"Matched modules: {len(modules)}")

        for module_name in modules:
            print(f"  - {module_name}")

    print("\n========== SUMMARY ==========")
    print(f"Total target modules: {len(report.target_modules)}")
    print(f"Missing suffixes: {report.missing_suffixes}")
    print(
        f"Excluded visual modules: "
        f"{len(report.excluded_visual_modules)}"
    )

    if report.missing_suffixes:
        print("WARNING: Not all intended targets were identified.")
    else:
        print("SUCCESS: All intended target suffixes were identified.")

    print("============================================\n")
