
"""Tests for classification metrics and paired prediction comparisons."""

import pytest

from medqa_project.evaluation.metrics import (
    compute_classification_metrics,
    compare_paired_predictions,
)


def make_records(gold_labels, predictions, valid_flags=None):
    """Build evaluation records in the canonical prediction format."""

    if valid_flags is None:
        valid_flags = [True] * len(gold_labels)

    return [
        {
            "example_id": f"example_{index}",
            "task_name": "medqa_mcq",
            "gold_label": gold,
            "prediction": prediction,
            "is_valid": valid,
        }
        for index, (gold, prediction, valid) in enumerate(
            zip(gold_labels, predictions, valid_flags)
        )
    ]


def test_all_correct_predictions():
    records = make_records(
        gold_labels=["A", "B", "C", "D"],
        predictions=["A", "B", "C", "D"],
    )

    metrics = compute_classification_metrics(records)

    assert metrics["accuracy"] == pytest.approx(1.0)
    assert metrics["macro_f1"] == pytest.approx(1.0)


def test_all_wrong_predictions():
    records = make_records(
        gold_labels=["A", "B", "C", "D"],
        predictions=["B", "C", "D", "A"],
    )

    metrics = compute_classification_metrics(records)

    assert metrics["accuracy"] == pytest.approx(0.0)
    assert metrics["macro_f1"] == pytest.approx(0.0)


def test_invalid_predictions_count_as_incorrect():
    records = make_records(
        gold_labels=["A", "B", "C"],
        predictions=["A", None, "INVALID"],
        valid_flags=[True, False, False],
    )

    metrics = compute_classification_metrics(records)

    assert metrics["accuracy"] == pytest.approx(1 / 3)
    assert metrics["num_examples"] == 3
    assert metrics["num_invalid"] == 2


def test_unsupported_prediction_label():
    records = make_records(
        gold_labels=["A", "B"],
        predictions=["A", "Z"],
        valid_flags=[True, False],
    )

    metrics = compute_classification_metrics(records)

    assert metrics["accuracy"] == pytest.approx(0.5)
    assert metrics["num_invalid"] == 1


def test_class_absent_from_predictions():
    records = make_records(
        gold_labels=["A", "B", "C", "D"],
        predictions=["A", "A", "A", "A"],
    )

    metrics = compute_classification_metrics(records)

    assert metrics["accuracy"] == pytest.approx(0.25)
    assert metrics["macro_f1"] < 1.0
    assert "confusion_matrix" in metrics


def test_class_imbalanced_predictions():
    records = make_records(
        gold_labels=["A"] * 8 + ["B"] * 2,
        predictions=["A"] * 8 + ["A", "B"],
    )

    metrics = compute_classification_metrics(records)

    assert metrics["accuracy"] == pytest.approx(0.9)
    assert 0.0 <= metrics["macro_f1"] <= 1.0


def test_pubmedqa_label_case_normalization():
    records = [
        {
            "example_id": "p1",
            "task_name": "pubmedqa_evidence",
            "gold_label": "yes",
            "prediction": "YES",
            "is_valid": True,
        },
        {
            "example_id": "p2",
            "task_name": "pubmedqa_evidence",
            "gold_label": "no",
            "prediction": "No",
            "is_valid": True,
        },
    ]

    metrics = compute_classification_metrics(records)

    assert metrics["accuracy"] == pytest.approx(1.0)


def test_empty_records_are_rejected():
    with pytest.raises((ValueError, ZeroDivisionError)):
        compute_classification_metrics([])


def test_paired_comparison_accepts_matching_examples():
    baseline = make_records(
        gold_labels=["A", "B", "C", "D"],
        predictions=["A", "A", "C", "C"],
    )

    candidate = make_records(
        gold_labels=["A", "B", "C", "D"],
        predictions=["A", "B", "C", "D"],
    )

    comparison = compare_paired_predictions(
        baseline,
        candidate,
    )

    assert comparison is not None


def test_paired_comparison_rejects_mismatched_example_ids():
    baseline = make_records(
        gold_labels=["A", "B"],
        predictions=["A", "B"],
    )

    candidate = make_records(
        gold_labels=["A", "B"],
        predictions=["A", "B"],
    )

    candidate[1]["example_id"] = "different_example"

    with pytest.raises((ValueError, AssertionError)):
        compare_paired_predictions(baseline, candidate)
