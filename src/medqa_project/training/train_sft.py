
"""Supervised fine-tuning pipeline for Qwen3.5-2B."""

import json
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from trl import SFTConfig, SFTTrainer
from trl.chat_template_utils import get_training_chat_template

from medqa_project.training.checkpointing import save_adapter_checkpoint
from medqa_project.training.precision import trainer_fp16_enabled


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
        fp16=trainer_fp16_enabled(config),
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
        overwrite=resume_from_checkpoint is not None,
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


def smoke_test_sft(
    model: Any,
    processor: Any,
    sample_record: dict[str, Any],
    config: dict[str, Any],
    output_dir: str | Path,
) -> dict[str, Any]:
    """Run one optimizer step and verify that a saved adapter reloads."""
    from tempfile import TemporaryDirectory

    from medqa_project.model.peft import count_trainable_parameters

    trainable = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    if not trainable or not any("lora_" in name for name, _ in trainable):
        raise RuntimeError("SFT smoke test requires trainable LoRA parameters.")

    original = {
        name: parameter.detach().cpu().clone()
        for name, parameter in trainable
    }
    active_adapter = getattr(model, "active_adapter", "default")
    if isinstance(active_adapter, list):
        active_adapter = active_adapter[0]

    sample_dataset = prepare_sft_dataset([sample_record])
    verify_assistant_only_mask(processor, sample_dataset[0]["messages"])

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    smoke_args = SFTConfig(
        output_dir=str(output_dir / "trainer_smoke"),
        max_steps=1,
        num_train_epochs=1,
        learning_rate=float(config.get("learning_rate", 2e-4)),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        max_length=int(config.get("max_sequence_length", 1024)),
        fp16=trainer_fp16_enabled(config),
        bf16=False,
        gradient_checkpointing=bool(
            config.get("gradient_checkpointing", True)
        ),
        packing=False,
        optim="adamw_torch",
        logging_steps=1,
        eval_strategy="no",
        save_strategy="no",
        report_to="none",
        seed=int(config.get("seed", 42)),
        data_seed=int(config.get("seed", 42)),
        remove_unused_columns=False,
        assistant_only_loss=True,
    )

    try:
        trainer = SFTTrainer(
            model=model,
            args=smoke_args,
            train_dataset=sample_dataset,
            processing_class=processor,
        )
        result = trainer.train()

        if trainer.state.global_step != 1:
            raise RuntimeError(
                "SFT smoke test did not complete exactly one optimizer step."
            )

        current = dict(model.named_parameters())
        changed = any(
            not torch.equal(original[name], current[name].detach().cpu())
            for name in original
        )
        if not changed:
            raise RuntimeError(
                "SFT smoke test did not update any LoRA adapter parameters."
            )

        with TemporaryDirectory() as temp_dir:
            model.save_pretrained(
                temp_dir,
                safe_serialization=True,
            )
            reload_name = "sft_smoke_roundtrip"
            model.load_adapter(
                temp_dir,
                adapter_name=reload_name,
                is_trainable=False,
            )
            if reload_name not in model.peft_config:
                raise RuntimeError("Saved SFT adapter did not reload.")
            model.delete_adapter(reload_name)

        return {
            "global_step": trainer.state.global_step,
            "adapter_parameters_updated": True,
            "adapter_save_reload": True,
            "train_loss": result.training_loss,
            "parameter_counts": count_trainable_parameters(model),
            "assistant_only_loss_mask_verified": True,
        }
    finally:
        current = dict(model.named_parameters())
        with torch.no_grad():
            for name, original_value in original.items():
                current[name].copy_(
                    original_value.to(current[name].device)
                )
        if active_adapter in model.peft_config:
            model.set_adapter(active_adapter)
