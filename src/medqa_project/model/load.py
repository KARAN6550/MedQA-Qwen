"""Qwen3.5-2B model loading utilities for text-only research."""

from dataclasses import dataclass
from typing import Any

import torch

DEFAULT_MODEL_ID = "Qwen/Qwen3.5-2B"


@dataclass
class LoadedModel:
    """Container for the loaded model and processor."""

    model: Any
    processor: Any
    model_id: str
    model_revision: str | None
    quantization: str
    device: str


def load_qwen35(
    config: dict[str, Any],
    training: bool = True,
) -> LoadedModel:
    """Load Qwen3.5-2B using the configured precision and quantization."""

    try:
        from transformers import (
            AutoModelForMultimodalLM,
            AutoProcessor,
            BitsAndBytesConfig,
        )
    except ImportError as exc:
        raise ImportError(
            "Required Transformers classes are unavailable. "
            "Install a compatible Transformers version with Qwen3.5 support."
        ) from exc

    model_id = config.get("model_id", DEFAULT_MODEL_ID)
    revision = config.get("model_revision")

    if model_id != DEFAULT_MODEL_ID:
        raise ValueError(
            f"This project requires {DEFAULT_MODEL_ID}, received {model_id}."
        )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is unavailable. The QLoRA T4 workflow requires a GPU."
        )

    device_name = torch.cuda.get_device_name(0)

    if config.get("compute_dtype", "float16") != "float16":
        raise ValueError(
            "The initial T4 configuration requires FP16 computation."
        )

    if config.get("bf16", False):
        raise ValueError("BF16 must remain disabled for the initial T4 setup.")

    print(f"Model: {model_id}")
    print(f"GPU: {device_name}")
    print(f"Free VRAM: {torch.cuda.mem_get_info()[0] / 1024**3:.2f} GB")

    processor_kwargs = {
        "trust_remote_code": config.get("trust_remote_code", False),
    }

    model_kwargs = {
        "device_map": "auto",
        "trust_remote_code": config.get("trust_remote_code", False),
        "attn_implementation": config.get(
            "attn_implementation", "sdpa"
        ),
        "dtype": torch.float16,
    }

    if revision:
        processor_kwargs["revision"] = revision
        model_kwargs["revision"] = revision

    quantization = "none"

    if config.get("load_in_4bit", True):
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=config.get(
                "bnb_4bit_quant_type", "nf4"
            ),
            bnb_4bit_use_double_quant=config.get(
                "bnb_4bit_use_double_quant", True
            ),
            bnb_4bit_compute_dtype=torch.float16,
        )

        model_kwargs["quantization_config"] = quantization_config
        quantization = "4-bit NF4"

    print(f"Quantization: {quantization}")
    print("Loading processor...")

    processor = AutoProcessor.from_pretrained(
        model_id,
        **processor_kwargs,
    )

    print("Loading model...")

    try:
        model = AutoModelForMultimodalLM.from_pretrained(
            model_id,
            **model_kwargs,
        )
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        raise RuntimeError(
            "CUDA out of memory while loading Qwen3.5-2B. "
            "Stop and inspect available VRAM before changing settings."
        ) from None

    # Qwen3.5 reads cache behavior from its nested text configuration.
    model.config.text_config.use_cache = not training

    resolved_revision = getattr(
        model.config,
        "_commit_hash",
        revision,
    )

    print("Model loaded successfully.")
    print(f"Resolved revision: {resolved_revision}")
    print(
        f"Allocated VRAM: "
        f"{torch.cuda.memory_allocated() / 1024**3:.2f} GB"
    )

    return LoadedModel(
        model=model,
        processor=processor,
        model_id=model_id,
        model_revision=resolved_revision,
        quantization=quantization,
        device=str(model.device),
    )
