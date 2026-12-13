
"""Classification metrics and statistical comparisons for MedQA and PubMedQA."""

from typing import Any

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


TASK_LABELS = {
    "medqa_mcq": ["A", "B", "C", "D"],
    "pubmedqa_evidence": ["yes", "no", "maybe"],
}

INVALID_LABEL = "__INVALID__"


def _normalize_label(value: Any, task_name: str) -> str | None:
    """Normalize a label and reject values outside the task schema."""

    if not isinstance(value, str):
        return None

    normalized = value.strip()

    if task_name == "medqa_mcq":
        normalized = normalized.upper()
    elif task_name == "pubmedqa_evidence":
        normalized = normalized.lower()
    else:
        raise ValueError(f"Unsupported task: {task_name}")

    if normalized not in TASK_LABELS[task_name]:
        return None

    return normalized


def _extract_labels(
    records: list[dict[str, Any]],
    task_name: str,
) -> tuple[list[str], list[str], list[bool]]:
    """Extract gold labels, predictions, and strict validity flags."""

    if task_name not in TASK_LABELS:
        raise ValueError(f"Unsupported task_name: {task_name}")

    if not records:
        raise ValueError("Cannot calculate metrics on an empty dataset.")

    y_true = []
    y_pred = []
    validity = []

    seen_ids = set()

    for index, record in enumerate(records):
        if record.get("task_name") != task_name:
            raise ValueError(
                f"Record {index} has task {record.get('task_name')!r}; "
                f"expected {task_name!r}."
            )

        example_id = record.get("example_id")
        if example_id is not None:
            if example_id in seen_ids:
                raise ValueError(f"Duplicate example_id: {example_id}")
            seen_ids.add(example_id)

        gold = _normalize_label(
            record.get("gold_label", record.get("label")),
            task_name,
        )

        if gold is None:
            raise ValueError(
                f"Record {index} has an invalid gold label."
            )

        prediction = _normalize_label(
            record.get("prediction"),
            task_name,
        )

        # The parser's validity flag is authoritative when present.
        parser_validity = record.get(
            "is_valid",
            prediction is not None,
        )

        is_valid = bool(parser_validity) and prediction is not None

        y_true.append(gold)
        y_pred.append(prediction if is_valid else INVALID_LABEL)
        validity.append(is_valid)

    return y_true, y_pred, validity


def compute_classification_metrics(
    records: list[dict[str, Any]],
    task_name: str,
) -> dict[str, Any]:
    """
    Calculate benchmark classification metrics.

    Invalid predictions:
    - Count as incorrect for accuracy.
    - Count as incorrect for macro-F1.
    - Appear as a separate predicted column in the confusion matrix.
    """

    labels = TASK_LABELS.get(task_name)

    if labels is None:
        raise ValueError(f"Unsupported task_name: {task_name}")

    y_true, y_pred, validity = _extract_labels(
        records=records,
        task_name=task_name,
    )

    accuracy = accuracy_score(y_true, y_pred)

    macro_f1 = f1_score(
        y_true,
        y_pred,
        labels=labels,
        average="macro",
        zero_division=0,
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=labels,
        output_dict=True,
        zero_division=0,
    )

    matrix_labels = labels + [INVALID_LABEL]

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=matrix_labels,
    )

    correct_count = sum(
        gold == prediction
        for gold, prediction in zip(y_true, y_pred)
    )

    invalid_count = sum(not value for value in validity)

    per_class = {
        label: {
            "precision": report[label]["precision"],
            "recall": report[label]["recall"],
            "f1": report[label]["f1-score"],
            "support": int(report[label]["support"]),
        }
        for label in labels
    }

    return {
        "task_name": task_name,
        "num_examples": len(records),
        "correct": correct_count,
        "incorrect": len(records) - correct_count,
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "valid_json_count": len(records) - invalid_count,
        "invalid_output_count": invalid_count,
        "json_validity_rate": float(
            (len(records) - invalid_count) / len(records)
        ),
        "invalid_output_rate": float(invalid_count / len(records)),
        "per_class": per_class,
        "confusion_matrix": {
            "labels": matrix_labels,
            "matrix": matrix.tolist(),
        },
        "classification_report": report,
    }


def bootstrap_accuracy_ci(
    records: list[dict[str, Any]],
    task_name: str,
    n_resamples: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Bootstrap a confidence interval for accuracy.

    Resampling is performed over individual evaluation examples.
    """

    if n_resamples < 1:
        raise ValueError("n_resamples must be positive.")

    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1.")

    y_true, y_pred, _ = _extract_labels(records, task_name)

    correctness = np.asarray(
        [gold == prediction for gold, prediction in zip(y_true, y_pred)],
        dtype=float,
    )

    rng = np.random.default_rng(seed)
    sample_size = len(correctness)

    bootstrap_scores = np.empty(n_resamples)

    for index in range(n_resamples):
        sampled_indices = rng.integers(
            0,
            sample_size,
            size=sample_size,
        )

        bootstrap_scores[index] = correctness[sampled_indices].mean()

    alpha = 1.0 - confidence_level

    lower, upper = np.quantile(
        bootstrap_scores,
        [alpha / 2, 1 - alpha / 2],
    )

    return {
        "accuracy": float(correctness.mean()),
        "confidence_level": confidence_level,
        "lower": float(lower),
        "upper": float(upper),
        "n_resamples": n_resamples,
        "seed": seed,
    }


def compare_paired_predictions(
    baseline_records: list[dict[str, Any]],
    candidate_records: list[dict[str, Any]],
    task_name: str,
    n_resamples: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Compare two models on exactly the same example IDs.

    Reports:
    - Accuracy for both models.
    - Candidate-minus-baseline accuracy difference.
    - Paired bootstrap confidence interval for that difference.
    - Exact two-sided McNemar/binomial test on discordant examples.
    """

    if not baseline_records or not candidate_records:
        raise ValueError("Both prediction collections are required.")

    if n_resamples < 1:
        raise ValueError("n_resamples must be positive.")

    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1.")

    baseline = {
        record["example_id"]: record
        for record in baseline_records
        if "example_id" in record
    }

    candidate = {
        record["example_id"]: record
        for record in candidate_records
        if "example_id" in record
    }

    if len(baseline) != len(baseline_records):
        raise ValueError(
            "Every baseline record needs a unique example_id."
        )

    if len(candidate) != len(candidate_records):
        raise ValueError(
            "Every candidate record needs a unique example_id."
        )

    if set(baseline) != set(candidate):
        raise ValueError(
            "Baseline and candidate must contain exactly the same example IDs."
        )

    ordered_ids = list(baseline)

    paired_baseline = [baseline[key] for key in ordered_ids]
    paired_candidate = [candidate[key] for key in ordered_ids]

    true_base, pred_base, _ = _extract_labels(
        paired_baseline,
        task_name,
    )

    true_candidate, pred_candidate, _ = _extract_labels(
        paired_candidate,
        task_name,
    )

    if true_base != true_candidate:
        raise ValueError("Gold labels differ between paired predictions.")

    base_correct = np.asarray([
        gold == prediction
        for gold, prediction in zip(true_base, pred_base)
    ])

    candidate_correct = np.asarray([
        gold == prediction
        for gold, prediction in zip(true_candidate, pred_candidate)
    ])

    baseline_accuracy = float(base_correct.mean())
    candidate_accuracy = float(candidate_correct.mean())

    paired_differences = (
        candidate_correct.astype(float)
        - base_correct.astype(float)
    )

    observed_difference = float(paired_differences.mean())

    rng = np.random.default_rng(seed)
    sample_size = len(paired_differences)

    bootstrap_differences = np.empty(n_resamples)

    for index in range(n_resamples):
        sampled_indices = rng.integers(
            0,
            sample_size,
            size=sample_size,
        )

        bootstrap_differences[index] = (
            paired_differences[sampled_indices].mean()
        )

    alpha = 1.0 - confidence_level

    lower, upper = np.quantile(
        bootstrap_differences,
        [alpha / 2, 1 - alpha / 2],
    )

    baseline_only_correct = int(
        np.sum(base_correct & ~candidate_correct)
    )

    candidate_only_correct = int(
        np.sum(~base_correct & candidate_correct)
    )

    discordant = baseline_only_correct + candidate_only_correct

    if discordant:
        mcnemar_p_value = float(
            binomtest(
                candidate_only_correct,
                n=discordant,
                p=0.5,
                alternative="two-sided",
            ).pvalue
        )
    else:
        mcnemar_p_value = 1.0

    return {
        "task_name": task_name,
        "num_examples": sample_size,
        "baseline_accuracy": baseline_accuracy,
        "candidate_accuracy": candidate_accuracy,
        "accuracy_difference": observed_difference,
        "paired_bootstrap_ci": {
            "confidence_level": confidence_level,
            "lower": float(lower),
            "upper": float(upper),
            "n_resamples": n_resamples,
            "seed": seed,
        },
        "baseline_only_correct": baseline_only_correct,
        "candidate_only_correct": candidate_only_correct,
        "discordant_pairs": discordant,
        "mcnemar_exact_p_value": mcnemar_p_value,
    }
