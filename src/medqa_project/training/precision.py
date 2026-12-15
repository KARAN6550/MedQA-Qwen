"""Precision policy for stable Qwen3.5 QLoRA training."""

from collections.abc import Mapping
from typing import Any


def trainer_fp16_enabled(config: Mapping[str, Any]) -> bool:
    """Return Trainer AMP setting, rejecting unstable FP16 autocast.

    FP16 remains enabled for the 4-bit bitsandbytes compute path in
    configs/model.yaml. Trainer-level AMP is separate: the tested Colab T4
    smoke test produced non-finite gradients in Qwen3.5 Gated DeltaNet.
    """
    value = config.get("fp16", False)

    if not isinstance(value, bool):
        raise ValueError("Trainer fp16 must be a boolean.")

    if value:
        raise ValueError(
            "Trainer FP16 mixed precision must remain disabled for the "
            "Qwen3.5 QLoRA pipeline; the tested Gated DeltaNet backward "
            "pass produced non-finite gradients with Trainer AMP. Keep "
            "the base-model/bitsandbytes compute dtype as float16."
        )

    return False
