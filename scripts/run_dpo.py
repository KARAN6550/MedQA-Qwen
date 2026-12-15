"""Run DPO from the validation-selected SFT adapter."""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

# Use the tested PyTorch fallback kernels for Qwen3.5 on the Colab T4.
os.environ["USE_HUB_KERNELS"] = "0"

from medqa_project.config import load_config
from medqa_project.data.prepare import read_jsonl
from medqa_project.evaluation.evaluate_local import evaluate_local
from medqa_project.model.load import load_qwen35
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
from medqa_project.training.checkpointing import load_adapter_checkpoint
from medqa_project.training.train_dpo import train_dpo

PROJECT_ROOT = Path(__file__).resolve().parents[1]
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
    parser.add_argument("--sft-adapter", type=Path, required=True)
    parser.add_argument("--preference-data", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--resume-from-checkpoint", type=Path, default=None)
    parser.add_argument("--tracking-uri", type=str, default="mlruns")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    args = parse_args()
    config = load_config(resolve_path(args.config))
    model_config = load_config(resolve_path(args.model_config))
    seed = args.seed if args.seed is not None else int(config.get("seed", 42))
    run_name = args.run_name or str(config.get("run_name", "dpo_run"))
    adapter_path = resolve_path(args.sft_adapter)
    preference_path = resolve_path(
        args.preference_data or config.get(
            "preference_data", "data/processed/pubmedqa_dpo_pairs.jsonl"
        )
    )
    output_dir = resolve_path(args.output_dir or config.get(
        "output_dir", f"outputs/dpo/{run_name}"
    ))
    resume_path = (
        resolve_path(args.resume_from_checkpoint)
        if args.resume_from_checkpoint
        else None
    )
    config = {
        **config,
        "seed": seed,
        "run_name": run_name,
        "sft_adapter_path": str(adapter_path),
        "resume_from_checkpoint": str(resume_path) if resume_path else None,
        "overwrite_adapter": resume_path is not None,
    }

    set_seed(seed)
    if not adapter_path.is_dir():
        raise FileNotFoundError(f"SFT adapter directory not found: {adapter_path}")
    preference_records = read_jsonl(preference_path)
    expected_count = int(config.get("preference_pairs", 250))
    if len(preference_records) != expected_count:
        raise ValueError(
            f"Expected exactly {expected_count} DPO pairs; found {len(preference_records)}."
        )
    preference_ids = [str(row["example_id"]) for row in preference_records]
    if len(set(preference_ids)) != len(preference_ids):
        raise ValueError("DPO preference data contains duplicate example IDs.")

    processed = resolve_path("data/processed")
    excluded_records = {}
    for name, filename in (
        ("sft", "pubmedqa_sft.jsonl"),
        ("dev", "pubmedqa_validation.jsonl"),
        ("test", "pubmedqa_test.jsonl"),
    ):
        excluded_records[name] = read_jsonl(processed / filename)
    excluded_ids = {
        str(row["example_id"])
        for rows in excluded_records.values()
        for row in rows
    }
    overlap = set(preference_ids) & excluded_ids
    if overlap:
        raise ValueError(
            f"DPO preference IDs overlap with PubMedQA SFT/dev/test: {len(overlap)}."
        )
    if args.dry_run:
        logger.info(
            "DPO dry-run passed: %s preference pairs, %s excluded IDs, adapter=%s",
            len(preference_records),
            len(excluded_ids),
            adapter_path,
        )
        return

    if (output_dir / "adapter").exists() and resume_path is None:
        raise FileExistsError(
            f"DPO adapter output already exists: {output_dir / 'adapter'}. "
            "Choose a new --run-name/output-dir or explicitly resume."
        )

    configure_tracking(tracking_uri=resolve_path(args.tracking_uri))
    output_dir.mkdir(parents=True, exist_ok=True)
    with start_mlflow_run(
        run_name=run_name,
        tags={"stage": "dpo", "base_model": model_config.get("model_id")},
    ) as run:
        log_params({
            **config,
            "preference_examples": len(preference_records),
            "excluded_pubmedqa_ids": len(excluded_ids),
            "sft_adapter_path": str(adapter_path),
        })
        log_config_artifact({"model": model_config, "training": config})
        git_metadata = log_git_metadata(PROJECT_ROOT)

        loaded = load_qwen35(model_config, training=True)
        model = load_adapter_checkpoint(
            base_model=loaded.model,
            checkpoint_dir=adapter_path,
            is_trainable=True,
        )

        result = train_dpo(
            model=model,
            processor=loaded.processor,
            preference_records=preference_records,
            config=config,
            output_dir=output_dir,
            excluded_example_ids=excluded_ids,
        )
        log_metric_history(result.get("dpo_log_history", []))

        # Evaluate DPO on the untouched validation manifests for both tasks.
        validation_summaries = {}
        for task_key, task_name, filename in (
            ("medqa", "medqa_mcq", "medqa_validation.jsonl"),
            ("pubmedqa", "pubmedqa_evidence", "pubmedqa_validation.jsonl"),
        ):
            rows = read_jsonl(processed / filename)
            if any(row.get("task_name") != task_name for row in rows):
                raise ValueError(
                    f"{filename} contains unexpected task records."
                )
            summary = evaluate_local(
                model=model,
                processor=loaded.processor,
                records=rows,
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
                artifact_name=f"dpo_validation_{task_key}.json",
                metric_prefix=f"validation.{task_key}",
            )

        metadata = {
            **result,
            "model_id": loaded.model_id,
            "model_revision": loaded.model_revision,
            "quantization": loaded.quantization,
            "reference_policy": "frozen_copy_of_selected_sft_adapter",
            "preference_origin": "synthetic_from_expert_gold_label",
            "validation": {
                key: value["metrics"]
                for key, value in validation_summaries.items()
            },
            "excluded_ids_count": len(excluded_ids),
            "excluded_ids_sha256": __import__("hashlib").sha256(
                "\n".join(sorted(excluded_ids)).encode("utf-8")
            ).hexdigest(),
            "git": git_metadata,
            "mlflow_run_id": run.info.run_id,
        }
        (output_dir / "dpo_run_summary.json").write_text(
            json.dumps(metadata, indent=2, default=str),
            encoding="utf-8",
        )
        log_dict_artifact(metadata, "dpo_run_summary.json")
        logger.info("DPO adapter saved at %s", result["checkpoint_path"])


if __name__ == "__main__":
    main()
