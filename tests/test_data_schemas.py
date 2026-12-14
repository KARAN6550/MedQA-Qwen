
"""Tests for MedQA and PubMedQA dataset schema normalization."""

import json

import pytest

from medqa_project.data.medqa import normalize_medqa_record
from medqa_project.data.pubmedqa import normalize_pubmedqa_record


def assert_canonical_record(record, expected_task, expected_source):
    """Check the shared normalized record structure."""

    required_fields = {
        "example_id",
        "source",
        "task_name",
        "messages",
        "target",
        "label",
        "split",
    }

    assert required_fields.issubset(record.keys())
    assert record["example_id"]
    assert record["source"] == expected_source
    assert record["task_name"] == expected_task
    assert record["split"] == "train"

    assert isinstance(record["messages"], list)
    assert len(record["messages"]) >= 2

    assert record["messages"][0]["role"] == "system"
    assert record["messages"][1]["role"] == "user"

    assert all(
        isinstance(message.get("content"), str)
        for message in record["messages"]
    )

    target = json.loads(record["target"])
    assert isinstance(target, dict)

    return target


def test_medqa_record_normalization():
    raw_record = {
        "question": "A patient presents with a medical condition. What is the best answer?",
        "options": {
            "A": "Option one",
            "B": "Option two",
            "C": "Option three",
            "D": "Option four",
        },
        "answer": "Option three",
        "answer_idx": "C",
    }

    record = normalize_medqa_record(
        raw_record,
        split="train",
    )

    target = assert_canonical_record(
        record,
        expected_task="medqa_mcq",
        expected_source="medqa",
    )

    assert record["label"] == "C"
    assert target == {"answer": "C"}

    user_content = record["messages"][1]["content"]

    assert raw_record["question"] in user_content
    assert "Option one" in user_content
    assert "Option four" in user_content


def test_pubmedqa_record_normalization():
    raw_record = {
        "pubid": "12345678",
        "question": "Does the intervention improve the measured outcome?",
        "context": [
            "The study included a control group.",
            "The measured outcome improved in the intervention group.",
        ],
        "final_decision": "yes",
        "long_answer": "This is a reference conclusion that must not enter the prompt.",
    }

    record = normalize_pubmedqa_record(
        raw_record,
        split="train",
    )

    target = assert_canonical_record(
        record,
        expected_task="pubmedqa_evidence",
        expected_source="pubmedqa",
    )

    assert record["label"] == "yes"
    assert target == {"decision": "yes"}

    user_content = record["messages"][1]["content"]

    assert raw_record["question"] in user_content
    assert "The study included a control group." in user_content
    assert raw_record["long_answer"] not in user_content


@pytest.mark.parametrize(
    "invalid_label",
    ["E", "Z", "", None],
)
def test_medqa_rejects_invalid_answer_labels(invalid_label):
    raw_record = {
        "question": "Example question",
        "options": {
            "A": "One",
            "B": "Two",
            "C": "Three",
            "D": "Four",
        },
        "answer": "One",
        "answer_idx": invalid_label,
    }

    with pytest.raises((ValueError, KeyError, TypeError)):
        normalize_medqa_record(raw_record, split="train")


@pytest.mark.parametrize(
    "invalid_label",
    ["unknown", "positive", "", None],
)
def test_pubmedqa_rejects_invalid_decisions(invalid_label):
    raw_record = {
        "pubid": "12345678",
        "question": "Example research question",
        "context": ["Example abstract context."],
        "final_decision": invalid_label,
        "long_answer": "Example conclusion.",
    }

    with pytest.raises((ValueError, KeyError, TypeError)):
        normalize_pubmedqa_record(raw_record, split="train")
