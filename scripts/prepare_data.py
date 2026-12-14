
"""CLI entry point for reproducible MedQA and PubMedQA preparation."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from medqa_project.data.prepare import prepare_datasets
from medqa_project.tracking.mlflow_utils import (
    configure_tracking,
    start_mlflow_run,
    log_params,
    log_config_artifact,
    log_git_metadata,
    log_directory,
    log_file,
    log_run_metadata,
)
from medqa_project.tracking.system_info import (
    collect_and_log_system_info,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load and validate the data preparation YAML configuration."""

    config_path = Path(config_path)

    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path

    if not config_path.is_file():
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}"
        )

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError("Configuration must contain a YAML mapping.")

    required_sections = {"medqa", "pubmedqa"}

    missing = required_sections - set(config)

    if missing:
        raise ValueError(
            f"Missing configuration sections: {sorted(missing)}"
        )

    medqa = config["medqa"]
    pubmedqa = config["pubmedqa"]

    if not isinstance(medqa, dict) or not isinstance(pubmedqa, dict):
        raise ValueError("MedQA and PubMedQA settings must be mappings.")

    if not medqa.get("dataset_id"):
        raise ValueError("medqa.dataset_id is required.")

    if not pubmedqa.get("source_repo"):
        raise ValueError("pubmedqa.source_repo is required.")

    return config


def validate_configuration(config: dict[str, Any]) -> None:
    """Validate required data preparation settings."""

    medqa = config["medqa"]
    pubmedqa = config["pubmedqa"]

    positive_fields = [
        ("medqa", "train_samples"),
        ("medqa", "validation_samples"),
        ("medqa", "test_samples"),
        ("pubmedqa", "sft_samples"),
        ("pubmedqa", "dpo_pairs"),
    ]

    for section_name, field_name in positive_fields:
        value = config[section_name].get(field_name)

        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(
                f"{section_name}.{field_name} must be a positive integer."
            )

    if pubmedqa["sft_samples"] + pubmedqa["dpo_pairs"] > 450:
        raise ValueError(
            "PubMedQA SFT and DPO samples exceed the planned "
            "fold-0 training pool of approximately 450 examples."
        )

    if medqa["train_samples"] > 10178:
        raise ValueError("MedQA training sample exceeds the planned split.")

    if medqa["validation_samples"] > 1272:
        raise ValueError("MedQA validation sample exceeds the planned split.")

    if medqa["test_samples"] > 1273:
        raise ValueError("MedQA test sample exceeds the planned split.")

    seed = config.get("seed", 42)

    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer.")


def _resolve_project_path(
    value: str | Path,
    default: str | Path,
) -> Path:
    """Resolve an output path relative to the repository root."""

    path = Path(value if value is not None else default)

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    return path.resolve()


def _write_json(path: Path, data: dict[str, Any]) -> None:
    """Write a JSON summary atomically."""

    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_suffix(path.suffix + ".tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False,
            default=str,
        )
        file.write("\n")

    temporary_path.replace(path)


def _log_preparation_artifacts(
    output_dir: Path,
    result: dict[str, Any],
) -> None:
    """Log generated manifests and data-quality artifacts."""

    manifest_dir = output_dir / "manifests"

    if manifest_dir.is_dir():
        log_directory(
            manifest_dir,
            artifact_path="manifests",
        )

    report_path = (
        output_dir.parent.parent
        / "reports"
        / "data_quality_report.md"
    )

    if report_path.is_file():
        log_file(
            report_path,
            artifact_path="reports",
        )

    # Log any additional artifact paths explicitly returned by
    # the preparation pipeline.
    artifact_paths = result.get("artifact_paths", [])

    for artifact in artifact_paths:
        artifact_path = Path(artifact)

        if not artifact_path.is_absolute():
            artifact_path = PROJECT_ROOT / artifact_path

        if artifact_path.is_file():
            log_file(artifact_path)
        elif artifact_path.is_dir():
            log_directory(artifact_path)


def _summarize_result(result: dict[str, Any]) -> dict[str, Any]:
    """Build a compact preparation summary without copying dataset rows."""

    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "completed",
    }

    # Keep only small, auditable metadata returned by preparation.
    for key in (
        "counts",
        "fingerprints",
        "source_revisions",
        "leakage_checks",
        "sampling_metadata",
    ):
        if key in result:
            summary[key] = result[key]

    return summary


def run_preparation(
    config: dict[str, Any],
    config_path: Path,
    run_name: str,
    output_dir: Path,
    tracking_uri: str,
) -> dict[str, Any]:
    """Execute preparation and track the complete run with MLflow."""

    configure_tracking(
        tracking_uri=tracking_uri,
        experiment_name="qwen35-medical-qa",
    )

    with start_mlflow_run(
        run_name=run_name,
        tags={
            "stage": "data_preparation",
            "project": "qwen35-medical-qa",
        },
    ) as run:

        log_params(config)

        log_run_metadata({
            "data.preparation.command": "scripts/prepare_data.py",
            "data.preparation.seed": config.get("seed", 42),
        })

        log_config_artifact(config)

        git_metadata = log_git_metadata(PROJECT_ROOT)

        collect_and_log_system_info(
            extra_metadata={
                "stage": "data_preparation",
                "git_commit": git_metadata["commit"],
                "data_seed": config.get("seed", 42),
            }
        )

        print("\nStarting dataset preparation...")

        # Public orchestration API from data/prepare.py.
        result = prepare_datasets(
            config=config,
            output_dir=output_dir,
        )

        if not isinstance(result, dict):
            raise TypeError(
                "prepare_datasets() must return a dictionary containing "
                "preparation metadata and artifact paths."
            )

        if result.get("leakage_checks_passed") is False:
            raise RuntimeError(
                "Data leakage validation failed. "
                "Dataset preparation cannot be marked successful."
            )

        summary = _summarize_result(result)
        summary["mlflow_run_id"] = run.info.run_id

        summary_path = output_dir / "preparation_summary.json"
        _write_json(summary_path, summary)

        _log_preparation_artifacts(
            output_dir=output_dir,
            result=result,
        )

        log_file(
            summary_path,
            artifact_path="preparation",
        )

        print("\nDataset preparation completed.")
        print(f"Output directory: {output_dir}")
        print(f"MLflow run ID: {run.info.run_id}")

        return summary


def build_argument_parser() -> argparse.ArgumentParser:
    """Create the command-line argument parser."""

    parser = argparse.ArgumentParser(
        description=(
            "Prepare deterministic MedQA and PubMedQA datasets "
            "for Qwen3.5-2B fine-tuning."
        )
    )

    parser.add_argument(
        "--config",
        type=str,
        default="configs/data.yaml",
        help="Path to the data preparation YAML configuration.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override the configuration seed.",
    )

    parser.add_argument(
        "--run-name",
        type=str,
        default="data_preparation",
        help="MLflow run name.",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/processed",
        help="Directory for generated datasets and artifacts.",
    )

    parser.add_argument(
        "--tracking-uri",
        type=str,
        default="mlruns",
        help="MLflow tracking URI or directory.",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration and imports without downloading data.",
    )

    return parser


def main() -> None:
    """CLI entry point."""

    parser = build_argument_parser()
    args = parser.parse_args()

    config_path = Path(args.config)

    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path

    config = load_config(config_path)

    if args.seed is not None:
        config["seed"] = args.seed

    validate_configuration(config)

    output_dir = _resolve_project_path(
        args.output_dir,
        "data/processed",
    )

    print("Configuration validation passed.")
    print(f"Seed: {config.get('seed', 42)}")
    print(f"Output directory: {output_dir}")

    if args.dry_run:
        print("Dry run successful. No downloads or training performed.")
        return

    summary = run_preparation(
        config=config,
        config_path=config_path,
        run_name=args.run_name,
        output_dir=output_dir,
        tracking_uri=args.tracking_uri,
    )

    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
