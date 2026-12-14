"""Tests for classification metrics and paired prediction comparisons."""

import pytest

from medqa_project.evaluation.metrics import (
    compare_paired_predictions,
    compute_classification_metrics,
)


def make_records(gold_labels, predictions, valid_flags=None, task_name="medqa_mcq"):
    if valid_flags is None:
        valid_flags = [True] * len(gold_labels)

    return [
        {
            "example_id": f"example_{index}",
            "task_name": task_name,
            "gold_label": gold,
            "prediction": prediction,
            "is_valid": valid,
        }
        for index, (gold, prediction, valid) in enumerate(
            zip(gold_labels, predictions, valid_flags)
        )
    ]


def test_all_correct_predictions():
    records = make_records(["A", "B", "C", "D"], ["A", "B", "C", "D"])
    metrics = compute_classification_metrics(records, task_name="medqa_mcq")
    assert metrics["accuracy"] == pytest.approx(1.0)
    assert metrics["macro_f1"] == pytest.approx(1.0)


def test_all_wrong_predictions():
    records = make_records(["A", "B", "C", "D"], ["B", "C", "D", "A"])
    metrics = compute_classification_metrics(records, task_name="medqa_mcq")
    assert metrics["accuracy"] == pytest.approx(0.0)
    assert metrics["macro_f1"] == pytest.approx(0.0)


def test_invalid_predictions_count_as_incorrect():
    records = make_records(
        ["A", "B", "C"],
        ["A", None, "INVALID"],
        [True, False, False],
    )
    metrics = compute_classification_metrics(records, task_name="medqa_mcq")
    assert metrics["accuracy"] == pytest.approx(1 / 3)
    assert metrics["num_examples"] == 3
    assert metrics["invalid_output_count"] == 2


def test_unsupported_prediction_label():
    records = make_records(["A", "B"], ["A", "Z"], [True, False])
    metrics = compute_classification_metrics(records, task_name="medqa_mcq")
    assert metrics["accuracy"] == pytest.approx(0.5)
    assert metrics["invalid_output_count"] == 1


def test_class_absent_from_predictions():
    records = make_records(["A", "B", "C", "D"], ["A", "A", "A", "A"])
    metrics = compute_classification_metrics(records, task_name="medqa_mcq")
    assert metrics["accuracy"] == pytest.approx(0.25)
    assert metrics["macro_f1"] < 1.0
    assert "confusion_matrix" in metrics


def test_class_imbalanced_predictions():
    records = make_records(["A"] * 8 + ["B"] * 2, ["A"] * 8 + ["A", "B"])
    metrics = compute_classification_metrics(records, task_name="medqa_mcq")
    assert metrics["accuracy"] == pytest.approx(0.9)
    assert 0.0 <= metrics["macro_f1"] <= 1.0


def test_pubmedqa_label_case_normalization():
    records = make_records(
        ["yes", "no", "maybe"],
        ["YES", "No", "MAYBE"],
        task_name="pubmedqa_evidence",
    )
    metrics = compute_classification_metrics(
        records,
        task_name="pubmedqa_evidence",
    )
    assert metrics["accuracy"] == pytest.approx(1.0)


def test_empty_records_are_rejected():
    with pytest.raises(ValueError, match="empty"):
        compute_classification_metrics([], task_name="medqa_mcq")


def test_paired_comparison_accepts_matching_examples():
    baseline = make_records(["A", "B", "C", "D"], ["A", "A", "C", "C"])
    candidate = make_records(["A", "B", "C", "D"], ["A", "B", "C", "D"])
    comparison = compare_paired_predictions(
        baseline,
        candidate,
        task_name="medqa_mcq",
        n_resamples=100,
    )
    assert comparison["num_examples"] == 4
    assert comparison["accuracy_difference"] == pytest.approx(0.5)


def test_paired_comparison_rejects_mismatched_example_ids():
    baseline = make_records(["A", "B"], ["A", "B"])
    candidate = make_records(["A", "B"], ["A", "B"])
    candidate[1]["example_id"] = "different_example"
    with pytest.raises(ValueError, match="same example IDs"):
        compare_paired_predictions(
            baseline,
            candidate,
            task_name="medqa_mcq",
        )
