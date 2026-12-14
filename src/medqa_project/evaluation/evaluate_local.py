
"""End-to-end local evaluation for MedQA and PubMedQA."""

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import json
import re

from medqa_project.evaluation.generate import generate_records
from medqa_project.evaluation.parse import parse_prediction_records
from medqa_project.evaluation.metrics import (
    bootstrap_accuracy_ci,
    compute_classification_metrics,
)


SUPPORTED_TASKS = {
    "medqa_mcq",
    "pubmedqa_evidence",
}


def _safe_name(value: str) -> str:
    """Convert a run name into a safe filename component."""
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._-")

    if not name:
        raise ValueError("Run name cannot be empty.")

    return name


def _atomic_write_json(path: Path, data: Any) -> None:
    """Write JSON safely through a temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_suffix(path.suffix + ".tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False,
        )
        file.write("\n")

    temporary_path.replace(path)


def _atomic_write_jsonl(
    path: Path,
    records: list[dict[str, Any]],
) -> None:
    """Write JSONL safely through a temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_suffix(path.suffix + ".tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(record, ensure_ascii=False, default=str)
                + "\n"
            )

    temporary_path.replace(path)


def _classify_error(record: dict[str, Any]) -> str:
    """Assign a conservative diagnostic category to an incorrect output."""

    if record.get("prediction") is not None:
        if record.get("prediction") != record.get("gold_label"):
            return "wrong_class_or_option"

    parse_error = record.get("parse_error")

    if parse_error == "empty_generation":
        return "no_answer"

    if parse_error == "invalid_json":
        return "invalid_json"

    if parse_error == "unsupported_label":
        return "unsupported_label"

    if parse_error == "duplicate_json_key":
        return "multiple_or_duplicate_fields"

    if parse_error:
        return "invalid_output_format"

    return "incorrect_prediction"


def _validate_evaluation_records(
    records: list[dict[str, Any]],
    task_name: str,
) -> None:
    """Validate task identity, IDs, messages, and gold labels."""

    if task_name not in SUPPORTED_TASKS:
        raise ValueError(
            f"Unsupported task_name: {task_name}. "
            f"Expected one of {sorted(SUPPORTED_TASKS)}."
        )

    if not records:
        raise ValueError("Evaluation records cannot be empty.")

    seen_ids = set()

    for index, record in enumerate(records):
        if record.get("task_name") != task_name:
            raise ValueError(
                f"Record {index} does not belong to {task_name}."
            )

        if not record.get("example_id"):
            raise ValueError(f"Record {index} has no example_id.")

        example_id = str(record["example_id"])

        if example_id in seen_ids:
            raise ValueError(
                f"Duplicate evaluation example ID: {example_id}"
            )

        seen_ids.add(example_id)

        if not isinstance(record.get("messages"), list):
            raise ValueError(
                f"Record {example_id} has no valid messages list."
            )

        if "label" not in record and "gold_label" not in record:
            raise ValueError(
                f"Record {example_id} has no gold label."
            )


def evaluate_local(
    model: Any,
    processor: Any,
    records: list[dict[str, Any]],
    task_name: str,
    output_dir: str | Path,
    run_name: str,
    model_id: str | None = None,
    max_new_tokens: int = 64,
    compute_bootstrap: bool = True,
    bootstrap_resamples: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Generate, parse, and evaluate local model predictions.

    Files written:
      predictions_<run>_<task>.jsonl
      errors_<run>_<task>.jsonl
      metrics_<run>_<task>.json

    Invalid predictions count as incorrect in benchmark metrics.
    No failed or invalid example is silently removed.
    """

    _validate_evaluation_records(records, task_name)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    safe_run_name = _safe_name(run_name)

    # Generate raw responses.
    generated_records = generate_records(
        model=model,
        processor=processor,
        records=records,
        max_new_tokens=max_new_tokens,
        model_id=model_id,
        run_name=run_name,
    )

    if len(generated_records) != len(records):
        raise RuntimeError(
            "Generation count does not match evaluation record count."
        )

    # Strictly parse model responses.
    parsed_records = parse_prediction_records(generated_records)

    if len(parsed_records) != len(records):
        raise RuntimeError(
            "Parsed prediction count does not match input count."
        )

    # Compute headline metrics.
    metrics = compute_classification_metrics(
        records=parsed_records,
        task_name=task_name,
    )

    if compute_bootstrap:
        metrics["accuracy_confidence_interval"] = bootstrap_accuracy_ci(
            records=parsed_records,
            task_name=task_name,
            n_resamples=bootstrap_resamples,
            confidence_level=confidence_level,
            seed=seed,
        )

    # Preserve every incorrect or invalid result for error analysis.
    errors = []

    for record in parsed_records:
        if (
            not record["is_valid"]
            or record["prediction"] != record["gold_label"]
        ):
            error_record = dict(record)
            error_record["error_category"] = _classify_error(record)
            errors.append(error_record)

    # Persist prediction records and metrics.
    prediction_path = output_dir / (
        f"predictions_{safe_run_name}_{task_name}.jsonl"
    )

    error_path = output_dir / (
        f"errors_{safe_run_name}_{task_name}.jsonl"
    )

    metrics_path = output_dir / (
        f"metrics_{safe_run_name}_{task_name}.json"
    )

    _atomic_write_jsonl(prediction_path, parsed_records)
    _atomic_write_jsonl(error_path, errors)

    evaluation_summary = {
        "run_name": run_name,
        "model_id": model_id or "model_id_from_checkpoint",
        "task_name": task_name,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "num_evaluation_examples": len(records),
        "num_predictions_saved": len(parsed_records),
        "num_errors_saved": len(errors),
        "max_new_tokens": max_new_tokens,
        "seed": seed,
        "metrics": metrics,
        "artifacts": {
            "predictions": str(prediction_path),
            "errors": str(error_path),
        },
    }

    _atomic_write_json(metrics_path, evaluation_summary)

    print("\nLocal evaluation completed.")
    print(f"Task: {task_name}")
    print(f"Examples: {len(parsed_records)}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro-F1: {metrics['macro_f1']:.4f}")
    print(f"Invalid outputs: {metrics['invalid_output_count']}")
    print(f"Predictions: {prediction_path}")
    print(f"Errors: {error_path}")
    print(f"Metrics: {metrics_path}")

    return evaluation_summary
