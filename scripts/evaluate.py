"""Evaluate base, SFT, DPO, or OpenAI models on fixed task manifests."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

from medqa_project.config import load_config
from medqa_project.data.prepare import read_jsonl
from medqa_project.evaluation.evaluate_local import evaluate_local
from medqa_project.evaluation.evaluate_openai import evaluate_openai
from medqa_project.model.load import load_qwen35
from medqa_project.reproducibility import set_seed
from medqa_project.tracking.mlflow_utils import (
    configure_tracking,
    log_config_artifact,
    log_evaluation_summary,
    log_git_metadata,
    log_params,
    start_mlflow_run,
)
from medqa_project.training.checkpointing import load_adapter_checkpoint

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TASKS = {
    "medqa": "medqa_mcq",
    "pubmedqa": "pubmedqa_evidence",
}
SPLIT_FILES = {
    "validation": {
        "medqa": "medqa_validation.jsonl",
        "pubmedqa": "pubmedqa_validation.jsonl",
    },
    "test": {
        "medqa": "medqa_test.jsonl",
        "pubmedqa": "pubmedqa_test.jsonl",
    },
}
logger = logging.getLogger(__name__)


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/baseline.yaml"))
    parser.add_argument("--model-config", type=Path, default=Path("configs/model.yaml"))
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument("--task", choices=["both", "medqa", "pubmedqa"], default="both")
    parser.add_argument("--model-state", choices=["base", "sft", "dpo", "openai"], default="base")
    parser.add_argument("--adapter-path", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/evaluations"))
    parser.add_argument("--tracking-uri", type=str, default="mlruns")
    parser.add_argument(
        "--reasoning-effort",
        choices=["low", "medium", "high", "xhigh"],
        default="low",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def validate_records(records: list[dict[str, Any]], task_name: str) -> None:
    if not records:
        raise ValueError(f"No records found for {task_name}.")
    seen = set()
    for index, row in enumerate(records):
        example_id = str(row.get("example_id", ""))
        if not example_id or example_id in seen:
            raise ValueError(f"Row {index} has a missing or duplicate example ID.")
        seen.add(example_id)
        if row.get("task_name") != task_name:
            raise ValueError(f"Record {example_id} belongs to an unexpected task.")
        if not isinstance(row.get("messages"), list) or not row["messages"]:
            raise ValueError(f"Record {example_id} has no messages.")
        if not isinstance(row.get("label", row.get("gold_label")), str):
            raise ValueError(f"Record {example_id} has no gold label.")
        if row["messages"][-1].get("role") != "user":
            raise ValueError(f"Record {example_id} must end with a user message.")


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    args = parse_args()
    config = load_config(resolve_path(args.config))
    model_config = load_config(resolve_path(args.model_config))
    seed = args.seed if args.seed is not None else int(config.get("seed", 42))
    run_name = args.run_name or f"{args.model_state}_{args.split}"
    output_root = resolve_path(args.output_dir) / run_name
    adapter_path = resolve_path(args.adapter_path) if args.adapter_path else None
    if args.model_state in {"sft", "dpo"} and adapter_path is None:
        raise ValueError(f"--adapter-path is required for {args.model_state}.")
    if adapter_path is not None and not adapter_path.is_dir():
        raise FileNotFoundError(f"Adapter directory not found: {adapter_path}")

    data_dir = resolve_path(config.get("data_dir", "data/processed"))
    task_keys = list(TASKS) if args.task == "both" else [args.task]
    data = {}
    for task_key in task_keys:
        filename = SPLIT_FILES[args.split][task_key]
        records = read_jsonl(data_dir / filename)
        validate_records(records, TASKS[task_key])
        data[task_key] = records
    set_seed(seed)

    if args.dry_run:
        logger.info(
            "Evaluation dry-run passed: model_state=%s split=%s counts=%s",
            args.model_state,
            args.split,
            {key: len(rows) for key, rows in data.items()},
        )
        return

    tracking_uri = str(args.tracking_uri)
    if "://" not in tracking_uri:
        tracking_uri = str(resolve_path(tracking_uri))
    configure_tracking(tracking_uri=tracking_uri)
    output_root.mkdir(parents=True, exist_ok=True)

    if args.model_state == "openai":
        openai_config = {
            **config.get("openai", {}),
            "reasoning_effort": args.reasoning_effort,
            "seed": seed,
            "mlflow_run_id": None,
        }
        for task_key, records in data.items():
            task_name = TASKS[task_key]
            current_name = f"{run_name}_{args.reasoning_effort}_{task_key}"
            with start_mlflow_run(
                run_name=current_name,
                tags={"stage": "openai_evaluation", "task": task_name},
            ):
                log_params({
                    "model_id": openai_config.get("openai_model_id", "gpt-6.3-astra"),
                    "split": args.split,
                    "reasoning_effort": args.reasoning_effort,
                    "examples": len(records),
                })
                log_config_artifact(openai_config)
                summary = evaluate_openai(
                    records=records,
                    task_name=task_name,
                    output_dir=output_root,
                    run_name=current_name,
                    config=openai_config,
                )
                log_evaluation_summary(summary)
        return

    loaded = load_qwen35(model_config, training=False)
    model = loaded.model
    if adapter_path is not None:
        model = load_adapter_checkpoint(
            base_model=model,
            checkpoint_dir=adapter_path,
            is_trainable=False,
        )

    for task_key, records in data.items():
        task_name = TASKS[task_key]
        current_name = f"{run_name}_{task_key}"
        with start_mlflow_run(
            run_name=current_name,
            tags={
                "stage": "model_evaluation",
                "model_state": args.model_state,
                "task": task_name,
                "split": args.split,
            },
        ):
            log_params({
                "model_id": loaded.model_id,
                "model_revision": loaded.model_revision,
                "model_state": args.model_state,
                "adapter_path": str(adapter_path) if adapter_path else None,
                "task_name": task_name,
                "split": args.split,
                "examples": len(records),
                "seed": seed,
            })
            log_config_artifact({
                "baseline": config,
                "model": model_config,
            })
            log_git_metadata(PROJECT_ROOT)
            summary = evaluate_local(
                model=model,
                processor=loaded.processor,
                records=records,
                task_name=task_name,
                output_dir=output_root,
                run_name=current_name,
                model_id=loaded.model_id,
                max_new_tokens=int(
                    config.get("generation", {}).get("max_new_tokens", 64)
                ),
                seed=seed,
            )
            log_evaluation_summary(summary)


if __name__ == "__main__":
    main()
