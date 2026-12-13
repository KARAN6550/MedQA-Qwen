
"""Supervised fine-tuning pipeline for Qwen3.5-2B."""

from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from transformers import TrainingArguments
from trl import SFTConfig, SFTTrainer

from medqa_project.model.checkpointing import (
    save_adapter_checkpoint,
)


def prepare_sft_dataset(
    records: list[dict[str, Any]],
    processor: Any,
) -> Dataset:
    """Convert canonical messages and targets into chat-formatted text."""

    examples = []

    for record in records:
        messages = record["messages"]
        target = record["target"]

        conversation = [
            *messages,
            {"role": "assistant", "content": target},
        ]

        text = processor.apply_chat_template(
            conversation,
            tokenize=False,
            add_generation_prompt=False,
        )

        examples.append({"text": text})

    if not examples:
        raise ValueError("SFT dataset cannot be empty.")

    return Dataset.from_list(examples)


def train_sft(
    model: Any,
    processor: Any,
    train_records: list[dict[str, Any]],
    eval_records: list[dict[str, Any]],
    config: dict[str, Any],
    output_dir: str | Path,
) -> dict[str, Any]:
    """Run one configured SFT experiment."""

    if not train_records or not eval_records:
        raise ValueError("Training and evaluation records are required.")

    train_dataset = prepare_sft_dataset(
        train_records,
        processor,
    )

    eval_dataset = prepare_sft_dataset(
        eval_records,
        processor,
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

    training_result = trainer.train()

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
    }
