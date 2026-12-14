
"""Supervised fine-tuning pipeline for Qwen3.5-2B."""

from pathlib import Path
from typing import Any
import json
import torch
from datasets import Dataset
from trl import SFTConfig, SFTTrainer

from medqa_project.training.checkpointing import save_adapter_checkpoint
from trl.chat_template_utils import get_training_chat_template


def prepare_sft_dataset(records):
    """
    Convert canonical SFT records into TRL conversational format.

    Each example contains system/user messages followed by the
    assistant target. TRL uses this format for assistant-only loss.
    """
    examples = []

    for record in records:
        messages = [dict(message) for message in record["messages"]]
        target = record["target"]

        if not isinstance(target, str):
            raise TypeError("SFT target must be a JSON string.")

        # Ensure the target is valid JSON.
        json.loads(target)

        if any(message["role"] == "assistant" for message in messages):
            raise ValueError(
                "Input messages must not already contain an assistant response."
            )

        messages.append({
            "role": "assistant",
            "content": target,
        })

        examples.append({"messages": messages})

    if not examples:
        raise ValueError("Cannot prepare an empty SFT dataset.")

    return Dataset.from_list(examples)


def train_sft(
    model: Any,
    processor: Any,
    train_records: list[dict[str, Any]],
    eval_records: list[dict[str, Any]],
    config: dict[str, Any],
    output_dir: str | Path,
    resume_from_checkpoint: str | Path | None = None,
) -> dict[str, Any]:
    """Run one configured SFT experiment."""

    if not train_records or not eval_records:
        raise ValueError("Training and evaluation records are required.")

    train_dataset = prepare_sft_dataset(train_records)

    eval_dataset = prepare_sft_dataset(eval_records)

    verify_assistant_only_mask(
        processor,
        train_dataset[0]["messages"],
    ) 
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    training_config = SFTConfig(
        output_dir=str(output_dir / "trainer"),
        num_train_epochs=config.get("num_train_epochs", 1),
        learning_rate=config.get("learning_rate", 2e-4),
        per_device_train_batch_size=config.get(
            "per_device_train_batch_size", 1
        ),
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=config.get(
            "gradient_accumulation_steps", 8
        ),
        max_length=config.get("max_sequence_length", 1024),
        fp16=True,
        bf16=False,
        gradient_checkpointing=config.get(
            "gradient_checkpointing", True
        ),
        packing=False,
        optim="adamw_torch",
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        weight_decay=0.0,
        max_grad_norm=1.0,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=50,
        save_strategy="steps",
        save_steps=50,
        save_total_limit=2,
        report_to="none",
        seed=config.get("seed", 42),
        data_seed=config.get("seed", 42),
        remove_unused_columns=False,
        assistant_only_loss=True,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=processor,
    )

    print("Starting SFT training...")
    print(f"Training examples: {len(train_dataset)}")
    print(f"Evaluation examples: {len(eval_dataset)}")

    training_result = trainer.train(
        resume_from_checkpoint=(
            str(resume_from_checkpoint)
            if resume_from_checkpoint is not None
            else None
        )
    )

    evaluation_result = trainer.evaluate()

    print("SFT training completed.")

    if torch.cuda.is_available():
        peak_vram_gb = round(
            torch.cuda.max_memory_allocated() / (1024**3),
            2,
        )
    else:
        peak_vram_gb = None

    checkpoint_path = save_adapter_checkpoint(
        model=trainer.model,
        processor=processor,
        output_dir=output_dir / "adapter",
        config=config,
        metadata={
            "run_name": config.get("run_name", "sft_experiment"),
            "training_metrics": training_result.metrics,
            "evaluation_metrics": evaluation_result,
            "peak_vram_gb": peak_vram_gb,
        },
    )

    return {
        "run_name": config.get("run_name", "sft_experiment"),
        "train_metrics": training_result.metrics,
        "eval_metrics": evaluation_result,
        "peak_vram_gb": peak_vram_gb,
        "checkpoint_path": str(checkpoint_path),
        "log_history": trainer.state.log_history,
        "elapsed_seconds": training_result.metrics.get("train_runtime"),
    }


def verify_assistant_only_mask(processor, sample_messages):
    """
    Verify that prompt tokens are excluded and assistant target
    tokens are included in the loss mask.
    """
    training_template = get_training_chat_template(
        processing_class=processor
    )

    if training_template is not None:
        processor.chat_template = training_template

    def to_list(value):
        if hasattr(value, "tolist"):
            value = value.tolist()

        if value and isinstance(value[0], list):
            value = value[0]

        return list(value)

    full = processor.apply_chat_template(
        sample_messages,
        tokenize=True,
        return_dict=True,
        return_assistant_tokens_mask=True,
    )

    prefix = processor.apply_chat_template(
        sample_messages[:-1],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
    )

    input_ids = to_list(full["input_ids"])
    prefix_ids = to_list(prefix["input_ids"])

    assistant_mask = full.get("assistant_masks")

    if assistant_mask is None:
        raise RuntimeError(
            "Assistant token mask was not returned. "
            "SFT training must not continue."
        )

    assistant_mask = to_list(assistant_mask)

    if len(input_ids) != len(assistant_mask):
        raise RuntimeError("Input IDs and assistant mask lengths differ.")

    if input_ids[:len(prefix_ids)] != prefix_ids:
        raise RuntimeError(
            "Prompt is not a prefix of the full conversation."
        )

    if any(assistant_mask[:len(prefix_ids)]):
        raise RuntimeError(
            "Prompt tokens are incorrectly included in the loss."
        )

    if not any(assistant_mask[len(prefix_ids):]):
        raise RuntimeError(
            "No assistant target tokens are included in the loss."
        )

    print(
        "Assistant-only masking verified:",
        f"{sum(assistant_mask)} assistant tokens;",
        f"{len(prefix_ids)} prompt tokens excluded."
    )
