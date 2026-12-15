"""Run a reproducible QLoRA SFT experiment and validate both tasks."""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any

# Use the tested PyTorch fallback kernels for Qwen3.5 on the Colab T4.
os.environ["USE_HUB_KERNELS"] = "0"

from medqa_project.config import load_config
from medqa_project.data.prepare import read_jsonl
from medqa_project.evaluation.evaluate_local import evaluate_local
from medqa_project.model.load import load_qwen35
from medqa_project.model.peft import prepare_lora_model
from medqa_project.reproducibility import set_seed
from medqa_project.tracking.mlflow_utils import (
    configure_tracking,
    log_config_artifact,
    log_dict_artifact,
    log_evaluation_summary,
    log_git_metadata,
    log_metric_history,
    log_params,
    start_mlflow_run,
)
from medqa_project.training.train_sft import smoke_test_sft, train_sft

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TASKS = {
    "medqa": ("medqa_mcq", "medqa_validation.jsonl"),
    "pubmedqa": ("pubmedqa_evidence", "pubmedqa_validation.jsonl"),
}
logger = logging.getLogger(__name__)


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, default=Path("configs/model.yaml"))
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--train-data", type=Path, default=None)
    parser.add_argument("--eval-data", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--resume-from-checkpoint", type=Path, default=None)
    parser.add_argument("--tracking-uri", type=str, default=Path("mlruns"))
    parser.add_argument("--skip-smoke-test", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def validate_records(records: list[dict[str, Any]], name: str, require_target: bool) -> None:
    if not records:
        raise ValueError(f"{name} dataset is empty.")
    seen = set()
    for index, row in enumerate(records):
        if not row.get("example_id") or row["example_id"] in seen:
            raise ValueError(f"{name} row {index} has a missing or duplicate example_id.")
        seen.add(row["example_id"])
        if not isinstance(row.get("messages"), list) or not row["messages"]:
            raise ValueError(f"{name} row {row['example_id']} has no messages.")
        if not isinstance(row.get("label", row.get("gold_label")), str):
            raise ValueError(f"{name} row {row['example_id']} has no gold label.")
        if require_target and not isinstance(row.get("target"), str):
            raise ValueError(f"{name} row {row['example_id']} has no SFT target.")


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    args = parse_args()
    config = load_config(resolve_path(args.config))
    model_config = load_config(resolve_path(args.model_config))
    seed = args.seed if args.seed is not None else int(config.get("seed", 42))
    run_name = args.run_name or str(config.get("run_name", "sft_run"))
    train_path = resolve_path(args.train_data or config.get(
        "train_data", "data/processed/sft_train.jsonl"
    ))
    eval_path = resolve_path(args.eval_data or config.get(
        "eval_data", "data/processed/sft_validation.jsonl"
    ))
    output_dir = resolve_path(args.output_dir or config.get(
        "output_dir", f"outputs/sft/{run_name}"
    ))
    resume_path = resolve_path(args.resume_from_checkpoint) if args.resume_from_checkpoint else None

    set_seed(seed)
    train_records = read_jsonl(train_path)
    eval_records = read_jsonl(eval_path)
    validate_records(train_records, "SFT train", require_target=True)
    validate_records(eval_records, "SFT validation", require_target=True)
    if len({r["example_id"] for r in train_records} & {r["example_id"] for r in eval_records}):
        raise ValueError("SFT training and validation IDs overlap.")
    if args.dry_run:
        logger.info(
            "SFT dry-run passed: %s train rows, %s validation rows, output=%s",
            len(train_records), len(eval_records), output_dir,
        )
        return
    if (output_dir / "adapter").exists() and resume_path is None:
        raise FileExistsError(
            f"Adapter output already exists: {output_dir / 'adapter'}. "
            "Choose a new --run-name/output-dir or explicitly resume."
        )

    configure_tracking(tracking_uri=resolve_path(args.tracking_uri))
    with start_mlflow_run(
        run_name=run_name,
        tags={"stage": "sft", "model_id": model_config.get("model_id")},
    ) as run:
        log_params({
            **config,
            "seed": seed,
            "model_id": model_config.get("model_id"),
            "train_examples": len(train_records),
            "validation_examples": len(eval_records),
            "train_data": str(train_path),
            "eval_data": str(eval_path),
        })
        log_config_artifact({"model": model_config, "training": config})
        git_meta = log_git_metadata(PROJECT_ROOT)

        loaded = load_qwen35(model_config, training=True)
        model, target_report = prepare_lora_model(
            model=loaded.model,
            config=config,
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "lora_target_report.json").write_text(
            json.dumps(target_report.to_dict(), indent=2),
            encoding="utf-8",
        )

        smoke_result = None
        if not args.skip_smoke_test:
            smoke_result = smoke_test_sft(
                model=model,
                processor=loaded.processor,
                sample_record=train_records[0],
                config={**config, "seed": seed},
                output_dir=output_dir,
            )
            log_dict_artifact(smoke_result, "sft_smoke_test.json")

        training_result = train_sft(
            model=model,
            processor=loaded.processor,
            train_records=train_records,
            eval_records=eval_records,
            config={**config, "seed": seed, "run_name": run_name},
            output_dir=output_dir,
            resume_from_checkpoint=resume_path,
        )
        log_metric_history(training_result.get("log_history", []))
        log_dict_artifact({
            "training": training_result,
            "smoke_test": smoke_result,
            "model_revision": loaded.model_revision,
            "model_id": loaded.model_id,
            "quantization": loaded.quantization,
            "git": git_meta,
            "lora_targets": target_report.to_dict(),
            "mlflow_run_id": run.info.run_id,
        }, "sft_run_metadata.json")

        # Score each task independently on validation only.
        validation_summaries = {}
        for task_key, (task_name, filename) in TASKS.items():
            records = read_jsonl(resolve_path(Path("data/processed") / filename))
            validate_records(records, f"{task_key} validation", require_target=False)
            summary = evaluate_local(
                model=model,
                processor=loaded.processor,
                records=records,
                task_name=task_name,
                output_dir=output_dir / "validation",
                run_name=f"{run_name}_validation",
                model_id=loaded.model_id,
                max_new_tokens=int(config.get("max_new_tokens", 64)),
                seed=seed,
            )
            validation_summaries[task_key] = summary
            log_evaluation_summary(
                summary,
                artifact_name=f"validation_{task_key}.json",
                metric_prefix=f"validation.{task_key}",
            )

        result = {
            "run_name": run_name,
            "adapter_path": training_result["checkpoint_path"],
            "train_metrics": training_result["train_metrics"],
            "eval_loss": training_result["eval_metrics"].get("eval_loss"),
            "validation": {
                key: value["metrics"]
                for key, value in validation_summaries.items()
            },
            "mlflow_run_id": run.info.run_id,
        }
        result_path = output_dir / "sft_run_summary.json"
        result_path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        log_dict_artifact(result, "sft_run_summary.json")
        logger.info("SFT adapter saved at %s", training_result["checkpoint_path"])


if __name__ == "__main__":
    main()
