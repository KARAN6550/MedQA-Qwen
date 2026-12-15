"""Tests for the actual MedQA and PubMedQA schema adapters."""

import json

import pytest

from medqa_project.data.medqa import (
    MedQASchemaError,
    normalize_medqa_row,
)
from medqa_project.data.prompts import (
    build_medqa_messages,
    build_pubmedqa_messages,
    format_medqa_target,
    format_pubmedqa_target,
)
from medqa_project.data.pubmedqa import (
    PubMedQASchemaError,
    normalize_pubmedqa_row,
)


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

    record = normalize_medqa_row(raw_record, split="train")

    assert record["source"] == "medqa"
    assert record["split"] == "train"
    assert record["question"] == raw_record["question"]
    assert record["options"] == raw_record["options"]
    assert record["answer_label"] == "C"
    assert record["answer_text"] == "Option three"
    assert record["example_id"]

    messages = build_medqa_messages(
        question=record["question"],
        options=record["options"],
    )
    target = format_medqa_target(record["answer_label"])

    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    assert raw_record["question"] in messages[1]["content"]
    assert all(
        option in messages[1]["content"]
        for option in raw_record["options"].values()
    )
    assert json.loads(target) == {"answer": "C"}


def test_medqa_answer_text_is_not_treated_as_label():
    raw_record = {
        "question": "Which option is correct?",
        "options": {
            "A": "Option one",
            "B": "Option two",
            "C": "D",
            "D": "Option four",
        },
        "answer": "D",
        "answer_idx": "C",
    }

    record = normalize_medqa_row(raw_record, split="train")

    assert record["answer_label"] == "C"
    assert record["answer_text"] == "D"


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

    record = normalize_pubmedqa_row(raw_record, split="train")

    assert record["source"] == "pubmedqa_pqa_l"
    assert record["split"] == "train"
    assert record["pmid"] == "12345678"
    assert record["question"] == raw_record["question"]
    assert record["context"] == " ".join(raw_record["context"])
    assert record["final_decision"] == "yes"
    assert record["long_answer"] == raw_record["long_answer"]
    assert record["example_id"] == "12345678"

    messages = build_pubmedqa_messages(
        question=record["question"],
        context=record["context"],
    )
    target = format_pubmedqa_target(record["final_decision"])

    user_content = messages[1]["content"]
    assert raw_record["question"] in user_content
    assert all(
        passage in user_content
        for passage in raw_record["context"]
    )
    assert raw_record["long_answer"] not in user_content
    assert json.loads(target) == {"decision": "yes"}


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
        "answer": "Not one of the options",
        "answer_idx": invalid_label,
    }

    with pytest.raises(MedQASchemaError):
        normalize_medqa_row(raw_record, split="train")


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

    with pytest.raises(PubMedQASchemaError):
        normalize_pubmedqa_row(raw_record, split="train")
