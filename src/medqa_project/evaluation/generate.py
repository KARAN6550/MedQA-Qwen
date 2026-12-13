
"""Deterministic text generation for Qwen3.5-2B evaluation."""

import hashlib
import json
from time import perf_counter
from typing import Any

import torch


def _get_tokenizer(processor: Any) -> Any:
    """Get the tokenizer associated with a processor."""
    tokenizer = getattr(processor, "tokenizer", processor)

    if not hasattr(tokenizer, "decode"):
        raise TypeError("Processor does not expose a compatible tokenizer.")

    return tokenizer


def _get_input_device(model: Any) -> torch.device:
    """Find the device used by the model's input embeddings."""
    try:
        device = model.get_input_embeddings().weight.device
        if device.type != "meta":
            return device
    except (AttributeError, RuntimeError):
        pass

    for parameter in model.parameters():
        if parameter.device.type != "meta":
            return parameter.device

    raise RuntimeError("Could not determine the model input device.")


def _validate_messages(messages: list[dict[str, Any]]) -> None:
    """Validate a text-only conversation ready for assistant generation."""
    if not isinstance(messages, list) or not messages:
        raise ValueError("Messages must be a non-empty list.")

    for message in messages:
        if not isinstance(message, dict):
            raise TypeError("Each message must be a dictionary.")

        if message.get("role") not in {"system", "user", "assistant"}:
            raise ValueError(f"Unsupported message role: {message.get('role')}")

        if not isinstance(message.get("content"), str):
            raise TypeError(
                "This project uses text-only messages with string content."
            )

    if messages[-1]["role"] != "user":
        raise ValueError(
            "The final message must be from the user before generation."
        )


def _hash_messages(messages: list[dict[str, Any]]) -> str:
    """Create a stable SHA256 hash of the exact prompt messages."""
    serialized = json.dumps(
        messages,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )

    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def generate_one(
    model: Any,
    processor: Any,
    messages: list[dict[str, Any]],
    max_new_tokens: int = 64,
) -> dict[str, Any]:
    """
    Generate one response using deterministic greedy decoding.

    Returns the raw assistant response, token counts, prompt hash,
    and elapsed generation time.
    """
    _validate_messages(messages)

    if not 1 <= max_new_tokens <= 64:
        raise ValueError("max_new_tokens must be between 1 and 64.")

    tokenizer = _get_tokenizer(processor)

    # Qwen3.5 text-only chat formatting.
    encoded = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )

    if "input_ids" not in encoded:
        raise RuntimeError("Chat template did not return input_ids.")

    device = _get_input_device(model)
    encoded = encoded.to(device)

    prompt_token_count = encoded["input_ids"].shape[-1]

    generation_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "num_beams": 1,
        "use_cache": True,
    }

    if tokenizer.pad_token_id is not None:
        generation_kwargs["pad_token_id"] = tokenizer.pad_token_id
    elif tokenizer.eos_token_id is not None:
        generation_kwargs["pad_token_id"] = tokenizer.eos_token_id

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    start_time = perf_counter()

    model.eval()

    with torch.inference_mode():
        generated = model.generate(
            **encoded,
            **generation_kwargs,
        )

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    elapsed_seconds = round(perf_counter() - start_time, 4)

    # Decoder-only generation returns the prompt followed by new tokens.
    sequences = (
        generated.sequences
        if hasattr(generated, "sequences")
        else generated
    )

    if sequences.ndim != 2 or sequences.shape[0] != 1:
        raise RuntimeError("Expected exactly one generated sequence.")

    generated_tokens = sequences[0, prompt_token_count:]

    raw_generation = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    ).strip()

    return {
        "raw_generation": raw_generation,
        "prompt_hash": _hash_messages(messages),
        "prompt_tokens": int(prompt_token_count),
        "completion_tokens": int(generated_tokens.numel()),
        "generation_time_seconds": elapsed_seconds,
        "generation_config": {
            "do_sample": False,
            "num_beams": 1,
            "max_new_tokens": max_new_tokens,
            "use_cache": True,
        },
    }


def generate_records(
    model: Any,
    processor: Any,
    records: list[dict[str, Any]],
    max_new_tokens: int = 64,
    model_id: str | None = None,
    run_name: str | None = None,
) -> list[dict[str, Any]]:
    """
    Generate predictions for a sequence of evaluation records.

    Each input record must contain:
      - example_id
      - messages
      - task_name
      - label (or gold_label)

    Records are processed individually to avoid padding and batching
    complications on the T4. Errors are raised rather than silently
    dropping examples.
    """
    if not records:
        raise ValueError("No evaluation records were supplied.")

    if model_id is None:
        model_id = getattr(
            getattr(model, "config", None),
            "_name_or_path",
            "unknown",
        )

    predictions = []

    for index, record in enumerate(records, start=1):
        if "example_id" not in record:
            raise ValueError(f"Record {index} has no example_id.")

        if "messages" not in record:
            raise ValueError(f"Record {index} has no messages.")

        if "task_name" not in record:
            raise ValueError(f"Record {index} has no task_name.")

        if "label" not in record and "gold_label" not in record:
            raise ValueError(f"Record {index} has no gold label.")

        generation = generate_one(
            model=model,
            processor=processor,
            messages=record["messages"],
            max_new_tokens=max_new_tokens,
        )

        prediction = {
            "example_id": record["example_id"],
            "task_name": record["task_name"],
            "source": record.get("source"),
            "gold_label": record.get(
                "label",
                record.get("gold_label"),
            ),
            "raw_generation": generation["raw_generation"],
            "prompt_hash": generation["prompt_hash"],
            "prompt_tokens": generation["prompt_tokens"],
            "completion_tokens": generation["completion_tokens"],
            "generation_time_seconds": generation[
                "generation_time_seconds"
            ],
            "model_id": model_id,
            "run_name": run_name,
            "generation_config": generation["generation_config"],
        }

        predictions.append(prediction)

        print(
            f"[{index}/{len(records)}] "
            f"{record['example_id']} | "
            f"{generation['generation_time_seconds']} sec"
        )

    return predictions
