
"""Direct Preference Optimization pipeline for Qwen3.5-2B."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

import torch
from datasets import Dataset
from peft import PeftModel
from trl import DPOConfig, DPOTrainer

from medqa_project.training.checkpointing import save_adapter_checkpoint
from medqa_project.training.precision import trainer_fp16_enabled

VALID_LABELS = {"yes", "no", "maybe"}
PREFERENCE_ORIGIN = "synthetic_from_expert_gold_label"


def _get_tokenizer(processor):
    """Return the tokenizer associated with a processor or tokenizer."""
    tokenizer = getattr(processor, "tokenizer", processor)

    if not hasattr(tokenizer, "encode") or not hasattr(tokenizer, "decode"):
        raise TypeError("A compatible tokenizer is required.")

    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token is None:
            raise ValueError(
                "Tokenizer has neither a pad token nor an EOS token."
            )
        tokenizer.pad_token = tokenizer.eos_token

    return tokenizer


def _validate_preference_record(record):
    """Validate one canonical PubMedQA preference pair."""

    required = {
        "example_id",
        "prompt",
        "chosen",
        "rejected",
        "gold_label",
        "negative_label",
        "source",
        "preference_origin",
    }

    missing = required - set(record)
    if missing:
        raise ValueError(f"Preference record is missing fields: {missing}")

    if record["source"] != "pubmedqa_pqa_l":
        raise ValueError("DPO records must originate from PubMedQA PQA-L.")

    if record["preference_origin"] != PREFERENCE_ORIGIN:
        raise ValueError("Unexpected preference-pair construction method.")

    if not isinstance(record["prompt"], str) or not record["prompt"].strip():
        raise ValueError("DPO prompt must be a non-empty string.")
    messages = record.get("messages")
    if (
        not isinstance(messages, list)
        or len(messages) != 2
        or messages[0].get("role") != "system"
        or messages[1].get("role") != "user"
        or messages[1].get("content") != record["prompt"]
    ):
        raise ValueError(
            "DPO preference pair must retain the canonical system/user messages."
        )

    gold = str(record["gold_label"]).lower()
    negative = str(record["negative_label"]).lower()

    if gold not in VALID_LABELS or negative not in VALID_LABELS:
        raise ValueError("Invalid PubMedQA preference label.")

    if gold == negative:
        raise ValueError("Chosen and rejected labels must be different.")

    try:
        chosen = json.loads(record["chosen"])
        rejected = json.loads(record["rejected"])
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("Chosen/rejected responses must be valid JSON.") from exc

    if chosen != {"decision": gold}:
        raise ValueError("Chosen response does not match the gold label.")

    if rejected != {"decision": negative}:
        raise ValueError("Rejected response does not match the negative label.")


def prepare_dpo_dataset(
    records: list[dict[str, Any]],
    processor: Any,
    max_prompt_length: int = 768,
    max_completion_length: int = 64,
    expected_count: int | None = 250,
) -> tuple[Dataset, dict[str, int]]:
    """
    Prepare standard TRL preference records.

    Prompts must already be rendered using the shared Qwen chat template,
    including the assistant generation prefix. The prompt must contain
    only the shared instructions, question, and abstract context.

    Long prompts are truncated from the end, preserving the beginning
    of the question/instruction. Completions exceeding the configured
    limit cause an error rather than being silently truncated.
    """

    if not records:
        raise ValueError("No DPO preference records were supplied.")

    if expected_count is not None and len(records) != expected_count:
        raise ValueError(
            f"Expected {expected_count} preference pairs; received {len(records)}."
        )

    tokenizer = _get_tokenizer(processor)

    seen_ids = set()
    examples = []
    truncated_prompts = 0

    for record in records:
        _validate_preference_record(record)

        example_id = str(record["example_id"])

        if example_id in seen_ids:
            raise ValueError(f"Duplicate DPO example ID: {example_id}")

        seen_ids.add(example_id)

        # Render the exact same system/user prompt used by baseline and SFT
        # with Qwen's configured processor chat template.
        try:
            prompt = processor.apply_chat_template(
                record["messages"],
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception as exc:
            raise RuntimeError(
                "Could not render DPO messages with the Qwen chat template."
            ) from exc

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(
                f"Rendered DPO prompt for {example_id} is empty."
            )
        chosen = record["chosen"]
        rejected = record["rejected"]

        prompt_ids = tokenizer.encode(
            prompt,
            add_special_tokens=False,
        )

        if len(prompt_ids) > max_prompt_length:
            # Keep the opening instructions/question and the final
            # assistant-generation boundary token sequence.
            tail_tokens = min(16, max_prompt_length // 8)
            head_tokens = max_prompt_length - tail_tokens
            prompt_ids = prompt_ids[:head_tokens] + prompt_ids[-tail_tokens:]
            prompt = tokenizer.decode(
                prompt_ids,
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            truncated_prompts += 1

        for response_name, response in (
            ("chosen", chosen),
            ("rejected", rejected),
        ):
            response_length = len(
                tokenizer.encode(response, add_special_tokens=False)
            )

            if response_length > max_completion_length:
                raise ValueError(
                    f"{response_name} response for {example_id} has "
                    f"{response_length} tokens; limit is {max_completion_length}."
                )

        examples.append({
            "prompt": prompt,
            "chosen": chosen,
            "rejected": rejected,
        })

    dataset = Dataset.from_list(examples)

    stats = {
        "num_pairs": len(dataset),
        "truncated_prompts": truncated_prompts,
        "max_prompt_length": max_prompt_length,
        "max_completion_length": max_completion_length,
    }

    return dataset, stats


def _validate_trainable_adapter(model):
    """Ensure DPO is continuing training an existing LoRA adapter."""

    if not isinstance(model, PeftModel):
        raise TypeError(
            "DPO requires the selected SFT checkpoint loaded as a PeftModel."
        )

    trainable = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]

    if not trainable:
        raise RuntimeError("No trainable adapter parameters were found.")

    if not any("lora_" in name.lower() for name, _ in trainable):
        raise RuntimeError(
            "No trainable LoRA parameters were found. "
            "Check that the SFT adapter was loaded with is_trainable=True."
        )

    vision_trainables = [
        name
        for name, _ in trainable
        if "vision" in name.lower() or "visual" in name.lower()
    ]

    if vision_trainables:
        raise RuntimeError(
            "Visual encoder parameters must remain frozen during DPO."
        )

    return trainable


def _build_dpo_config(
    config: dict[str, Any],
    output_dir: Path,
    smoke_test: bool = False,
) -> DPOConfig:
    """Build DPOConfig using the current TRL configuration interface."""

    max_prompt_length = int(config.get("max_prompt_length", 768))
    max_completion_length = int(config.get("max_completion_length", 64))

    return DPOConfig(
        output_dir=str(output_dir),
        beta=config.get("beta", 0.1),
        learning_rate=config.get("learning_rate", 5e-6),
        num_train_epochs=config.get("num_train_epochs", 1),
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=(
            1 if smoke_test
            else config.get("gradient_accumulation_steps", 8)
        ),
        max_steps=1 if smoke_test else -1,
        max_length=max_prompt_length + max_completion_length,
        truncation_mode="keep_start",
        fp16=trainer_fp16_enabled(config),
        bf16=False,
        gradient_checkpointing=config.get("gradient_checkpointing", True),
        optim="adamw_torch",
        lr_scheduler_type="cosine",
        weight_decay=0.0,
        max_grad_norm=1.0,
        logging_steps=1 if smoke_test else 10,
        eval_strategy="no",
        save_strategy="no" if smoke_test else "steps",
        save_steps=config.get("save_steps", 25),
        save_total_limit=2,
        report_to="none",
        run_name=(
            f"{config.get('run_name', 'dpo_experiment')}_smoke"
            if smoke_test
            else config.get("run_name", "dpo_experiment")
        ),
        seed=config.get("seed", 42),
        data_seed=config.get("seed", 42),
        precompute_ref_log_probs=True,
    )


def smoke_test_dpo(
    model: PeftModel,
    processor: Any,
    sample_record: dict[str, Any],
    config: dict[str, Any],
    output_dir: str | Path,
) -> dict[str, Any]:
    """
    Run one optimizer step, verify DPO metrics and adapter round-trip,
    then restore the original SFT adapter weights.
    """

    trainable = _validate_trainable_adapter(model)

    original_weights = {
        name: parameter.detach().cpu().clone()
        for name, parameter in trainable
    }

    active_adapter = getattr(model, "active_adapter", "default")
    if isinstance(active_adapter, list):
        active_adapter = active_adapter[0]

    changed = False

    try:
        smoke_dataset, _ = prepare_dpo_dataset(
            records=[sample_record],
            processor=processor,
            expected_count=1,
            max_prompt_length=config.get("max_prompt_length", 768),
            max_completion_length=config.get("max_completion_length", 64),
        )

        smoke_dir = Path(output_dir) / "dpo_smoke"

        smoke_args = _build_dpo_config(
            config=config,
            output_dir=smoke_dir,
            smoke_test=True,
        )

        trainer = DPOTrainer(
            model=model,
            ref_model=None,
            args=smoke_args,
            train_dataset=smoke_dataset,
            processing_class=processor,
        )

        result = trainer.train()

        if trainer.state.global_step != 1:
            raise RuntimeError(
                "DPO smoke test did not complete exactly one optimizer step."
            )

        current_parameters = dict(model.named_parameters())

        changed = any(
            not torch.equal(
                original_weights[name],
                current_parameters[name].detach().cpu(),
            )
            for name in original_weights
        )

        if not changed:
            raise RuntimeError(
                "DPO smoke test did not update any adapter parameters."
            )

        # Verify that the trained adapter can be saved and loaded.
        with TemporaryDirectory() as temp_dir:
            model.save_pretrained(
                temp_dir,
                safe_serialization=True,
            )

            smoke_adapter_name = "dpo_smoke_roundtrip"

            model.load_adapter(
                temp_dir,
                adapter_name=smoke_adapter_name,
                is_trainable=True,
            )

            model.delete_adapter(smoke_adapter_name)

        history = trainer.state.log_history

        if not any(
            any(key.startswith(("logps/", "rewards/")) for key in entry)
            for entry in history
        ):
            raise RuntimeError(
                "DPO log-probability/reward metrics were not recorded."
            )

        return {
            "global_step": trainer.state.global_step,
            "adapter_parameters_updated": changed,
            "adapter_save_reload": True,
            "training_metrics": result.metrics,
            "log_history": history,
        }

    finally:
        # Restore the selected SFT adapter after the temporary smoke run.
        current_parameters = dict(model.named_parameters())

        with torch.no_grad():
            for name, original in original_weights.items():
                current_parameters[name].copy_(
                    original.to(current_parameters[name].device)
                )

        if active_adapter in model.peft_config:
            model.set_adapter(active_adapter)
        # DPOTrainer adds a frozen "ref" adapter to PEFT models when
        # ref_model=None. Remove it after smoke so the real trainer can
        # create a clean reference copy from the restored SFT adapter.
        if "ref" in model.peft_config:
            model.delete_adapter("ref")


def train_dpo(
    model: PeftModel,
    processor: Any,
    preference_records: list[dict[str, Any]],
    config: dict[str, Any],
    output_dir: str | Path,
    excluded_example_ids: set[str] | None = None,
) -> dict[str, Any]:
    """
    Continue training the validation-selected SFT adapter with DPO.

    With a PEFT policy and ref_model=None, TRL creates a frozen reference
    adapter copied from the active selected SFT adapter. This avoids
    loading a second full base model. Reference log probabilities are
    precomputed according to the configured TRL DPOConfig.
    """

    if not preference_records:
        raise ValueError("DPO preference records are required.")

    excluded_example_ids = excluded_example_ids or set()

    overlap = {
        str(record["example_id"])
        for record in preference_records
    } & {str(example_id) for example_id in excluded_example_ids}

    if overlap:
        raise ValueError(
            f"DPO records overlap with excluded partitions: {len(overlap)} IDs."
        )

    trainable = _validate_trainable_adapter(model)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    max_prompt_length = int(config.get("max_prompt_length", 768))
    max_completion_length = int(config.get("max_completion_length", 64))

    train_dataset, dataset_stats = prepare_dpo_dataset(
        records=preference_records,
        processor=processor,
        max_prompt_length=max_prompt_length,
        max_completion_length=max_completion_length,
        expected_count=config.get("preference_pairs", 250),
    )

    if config.get("run_smoke_test", True):
        smoke_result = smoke_test_dpo(
            model=model,
            processor=processor,
            sample_record=preference_records[0],
            config=config,
            output_dir=output_dir,
        )
    else:
        raise RuntimeError(
            "The DPO smoke test cannot be skipped for this project."
        )

    model.config.use_cache = False

    training_args = _build_dpo_config(
        config=config,
        output_dir=output_dir / "trainer",
        smoke_test=False,
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=training_args,
        train_dataset=train_dataset,
        processing_class=processor,
    )

    print("Starting DPO training...")
    print(f"Preference pairs: {len(train_dataset)}")
    print(f"Prompt truncations: {dataset_stats['truncated_prompts']}")
    print(f"Trainable adapter tensors: {len(trainable)}")
    print("Reference policy: frozen copy of the selected SFT adapter")
    print("Reference log probabilities: precomputed")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    start_time = perf_counter()

    training_result = trainer.train(
        resume_from_checkpoint=config.get("resume_from_checkpoint")
    )

    elapsed_seconds = round(perf_counter() - start_time, 2)

    if torch.cuda.is_available():
        peak_vram_gb = round(
            torch.cuda.max_memory_allocated() / (1024**3),
            2,
        )
    else:
        peak_vram_gb = None

    dpo_log_history = trainer.state.log_history

    # Keep the trained policy adapter only in the final inference artifact.
    if "ref" in model.peft_config:
        model.set_adapter("default")
        model.delete_adapter("ref")

    checkpoint_path = save_adapter_checkpoint(
        model=trainer.model,
        processor=processor,
        output_dir=output_dir / "adapter",
        config=config,
        overwrite=bool(config.get("overwrite_adapter", False)),
        metadata={
            "run_name": config.get("run_name", "dpo_experiment"),
            "training_metrics": training_result.metrics,
            "dpo_log_history": dpo_log_history,
            "dataset_stats": dataset_stats,
            "preference_origin": PREFERENCE_ORIGIN,
            "num_preference_pairs": len(train_dataset),
            "smoke_test": smoke_result,
            "elapsed_seconds": elapsed_seconds,
            "peak_vram_gb": peak_vram_gb,
            "reference_policy": "frozen_copy_of_selected_sft_adapter",
        },
    )

    print("DPO training completed.")

    return {
        "run_name": config.get("run_name", "dpo_experiment"),
        "train_metrics": training_result.metrics,
        "dpo_log_history": dpo_log_history,
        "dataset_stats": dataset_stats,
        "smoke_test": smoke_result,
        "elapsed_seconds": elapsed_seconds,
        "peak_vram_gb": peak_vram_gb,
        "checkpoint_path": str(checkpoint_path),
    }
