
"""Export evaluation metrics and generate the experiment results report."""

from __future__ import annotations

import argparse
import csv
import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

logger = logging.getLogger(__name__)

TASK_LABELS = {
    "medqa": ["A", "B", "C", "D"],
    "pubmedqa": ["yes", "no", "maybe"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export experiment metrics and Markdown report."
    )
    parser.add_argument(
        "--predictions-dir",
        type=Path,
        nargs="+",
        default=[
            Path("outputs/baselines"),
            Path("outputs/evaluations"),
        ],
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/experiment_results.md"),
    )
    parser.add_argument(
        "--tables-dir",
        type=Path,
        default=Path("reports/tables"),
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path}, line {line_number}: {exc}"
                ) from exc

            if not isinstance(record, dict):
                raise ValueError(
                    f"Expected a JSON object in {path}, line {line_number}."
                )

            records.append(record)

    return records


def infer_task(path: Path, record: dict[str, Any]) -> str:
    task = str(
        record.get("task_name")
        or record.get("task")
        or record.get("dataset")
        or path.stem
    ).lower()

    if "pubmed" in task:
        return "pubmedqa"

    if "medqa" in task:
        return "medqa"

    return task


def normalize_label(value: Any, task: str) -> str:
    if isinstance(value, dict):
        value = value.get("answer", value.get("decision"))

    if value is None:
        return "__INVALID__"

    label = str(value).strip()

    if task == "medqa":
        label = label.upper()
    elif task == "pubmedqa":
        label = label.lower()

    allowed = TASK_LABELS.get(task)

    if allowed and label not in allowed:
        return "__INVALID__"

    return label


def extract_prediction(
    record: dict[str, Any],
    task: str,
) -> tuple[str, bool]:
    value = (
        record.get("parsed_prediction")
        if "parsed_prediction" in record
        else record.get("prediction")
    )

    if value is None:
        value = record.get("predicted_label")

    prediction = normalize_label(value, task)

    validity = record.get(
        "valid",
        record.get("is_valid", prediction != "__INVALID__"),
    )

    is_valid = bool(validity) and prediction != "__INVALID__"

    if not is_valid:
        prediction = "__INVALID__"

    return prediction, is_valid


def calculate_metrics(
    records: list[dict[str, Any]],
    task: str,
) -> dict[str, Any]:
    gold_labels = []
    predictions = []
    invalid_count = 0

    for record in records:
        gold = normalize_label(record.get("gold_label"), task)
        prediction, is_valid = extract_prediction(record, task)

        if gold == "__INVALID__":
            raise ValueError(
                f"Missing or unsupported gold label for task {task}: "
                f"{record.get('example_id', 'unknown example')}"
            )

        gold_labels.append(gold)
        predictions.append(prediction)

        if not is_valid:
            invalid_count += 1

    if not gold_labels:
        raise ValueError("Cannot calculate metrics for an empty dataset.")

    class_labels = TASK_LABELS.get(
        task,
        sorted(set(gold_labels)),
    )

    matrix_labels = class_labels + ["__INVALID__"]

    return {
        "task": task,
        "num_examples": len(gold_labels),
        "num_invalid": invalid_count,
        "invalid_rate": invalid_count / len(gold_labels),
        "accuracy": accuracy_score(gold_labels, predictions),
        "macro_f1": f1_score(
            gold_labels,
            predictions,
            labels=class_labels,
            average="macro",
            zero_division=0,
        ),
        "per_class": classification_report(
            gold_labels,
            predictions,
            labels=class_labels,
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            gold_labels,
            predictions,
            labels=matrix_labels,
        ).tolist(),
        "confusion_labels": matrix_labels,
    }


def collect_results(
    directories: list[Path],
) -> list[dict[str, Any]]:
    results = []

    for directory in directories:
        if not directory.exists():
            logger.info("Prediction directory not found: %s", directory)
            continue

        for path in sorted(directory.rglob("*.jsonl")):
            # Error-analysis files intentionally repeat failed predictions.
            # They are not a second evaluation run and must not be aggregated.
            if path.name.startswith("errors_") or path.name.startswith("openai_errors_"):
                continue
            records = read_jsonl(path)

            if not records:
                logger.warning("Skipping empty prediction file: %s", path)
                continue

            grouped: dict[str, list[dict[str, Any]]] = {}

            for record in records:
                task = infer_task(path, record)
                grouped.setdefault(task, []).append(record)

            for task, task_records in grouped.items():
                metrics = calculate_metrics(task_records, task)

                metrics["run_name"] = path.stem
                metrics["source_file"] = str(path)

                model_id = task_records[0].get(
                    "model_id",
                    task_records[0].get("model_name", "not recorded"),
                )
                metrics["model_id"] = model_id

                results.append(metrics)

    return results


def save_tables(
    results: list[dict[str, Any]],
    tables_dir: Path,
) -> None:
    tables_dir.mkdir(parents=True, exist_ok=True)

    csv_path = tables_dir / "evaluation_metrics.csv"

    columns = [
        "run_name",
        "model_id",
        "task",
        "num_examples",
        "num_invalid",
        "invalid_rate",
        "accuracy",
        "macro_f1",
        "source_file",
    ]

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()

        for result in results:
            writer.writerow({
                key: result[key]
                for key in columns
            })

    for result in results:
        filename = (
            f"{result['run_name']}_{result['task']}_confusion.json"
        )

        confusion_data = {
            "labels": result["confusion_labels"],
            "matrix": result["confusion_matrix"],
        }

        (tables_dir / filename).write_text(
            json.dumps(confusion_data, indent=2),
            encoding="utf-8",
        )

    metrics_json = [
        {
            key: value
            for key, value in result.items()
            if key not in {"per_class", "confusion_matrix"}
        }
        for result in results
    ]

    (tables_dir / "evaluation_metrics.json").write_text(
        json.dumps(metrics_json, indent=2),
        encoding="utf-8",
    )


def build_report(results: list[dict[str, Any]]) -> str:
    lines = [
        "# Experiment Results",
        "",
        "## 1. Executive summary",
        "",
    ]

    if not results:
        lines.extend([
            "No evaluation prediction files were found. "
            "No performance results are reported.",
            "",
        ])
    else:
        total = sum(item["num_examples"] for item in results)
        lines.extend([
            f"Evaluation result groups: {len(results)}.",
            f"Total evaluated prediction rows: {total}.",
            "All reported metrics were calculated from saved prediction files.",
            "",
        ])

    lines.extend([
        "## 2. Research question and hypotheses",
        "",
        "Does supervised fine-tuning on medical examination questions, "
        "followed by a small preference-optimization stage, improve "
        "benchmark performance?",
        "",
        "## 3. Model",
        "",
        "The planned base model is `Qwen/Qwen3.5-2B`. Record the resolved "
        "model revision, quantization, and actual LoRA targets from "
        "the experiment metadata before drawing conclusions.",
        "",
        "## 4. Datasets",
        "",
        "The planned benchmarks are MedQA and PubMedQA. Record dataset "
        "revisions, split manifests, sample counts, and leakage-audit "
        "results from the saved data artifacts.",
        "",
        "## 5. Methodology",
        "",
        "The experiment plan includes zero-shot and few-shot baselines, "
        "QLoRA SFT runs, a data-size ablation, and DPO using "
        "synthetic label-derived preference pairs.",
        "",
        "## 6. Environment",
        "",
        "Add the recorded Colab GPU, VRAM, Python, CUDA, and package "
        "versions from the run metadata.",
        "",
        "## 7. Results",
        "",
        "| Run | Model | Task | Examples | Accuracy | Macro-F1 | Invalid rate |",
        "|---|---|---|---:|---:|---:|---:|",
    ])

    for result in results:
        lines.append(
            f"| {result['run_name']} "
            f"| {result['model_id']} "
            f"| {result['task']} "
            f"| {result['num_examples']} "
            f"| {result['accuracy']:.4f} "
            f"| {result['macro_f1']:.4f} "
            f"| {result['invalid_rate']:.4f} |"
        )

    lines.extend([
        "",
        "Per-class precision, recall, F1, and confusion matrices "
        "are saved under `reports/tables/`.",
        "",
        "## 8. Ablation analysis",
        "",
        "Compare the rank-8, rank-16, and data-size ablation runs "
        "after their evaluation artifacts are available.",
        "",
        "## 9. Alignment analysis",
        "",
        "Report DPO reward and preference metrics only when those "
        "measurements are present in the saved training artifacts.",
        "",
        "## 10. Error analysis",
        "",
        "Review incorrect and invalid predictions in the saved JSONL "
        "files. Do not include private chain-of-thought.",
        "",
        "## 11. Limitations",
        "",
        "This is a public-dataset benchmark experiment, not clinical "
        "validation. Synthetic label-derived preference pairs are not "
        "human preference annotations. Small benchmark differences "
        "should be interpreted cautiously.",
        "",
        "## 12. Reproducibility",
        "",
        "See the saved YAML configurations, data manifests, prediction "
        "files, MLflow run IDs, and Git revision for experiment details.",
        "",
        "## 13. Conclusion and next steps",
        "",
        "Complete this section after reviewing all measured results. "
        "Do not infer improvements when the required evaluations "
        "have not been run.",
        "",
    ])

    return "\n".join(lines)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    args = parse_args()

    results = collect_results(args.predictions_dir)

    args.tables_dir.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    save_tables(results, args.tables_dir)

    report = build_report(results)
    args.output.write_text(report, encoding="utf-8")

    logger.info("Processed %d evaluation result groups.", len(results))
    logger.info("Metrics saved to: %s", args.tables_dir)
    logger.info("Report saved to: %s", args.output)


if __name__ == "__main__":
    main()
