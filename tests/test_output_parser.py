"""Tests for strict MedQA and PubMedQA model-output parsing."""

import pytest

from medqa_project.evaluation.parse import parse_generation


def assert_valid_result(result, expected_label):
    assert result["is_valid"] is True
    assert result["prediction"] == expected_label
    assert result["parse_error"] is None


def assert_invalid_result(result):
    assert result["is_valid"] is False
    assert result["prediction"] is None
    assert result["parse_error"]


@pytest.mark.parametrize(
    "raw_output, expected",
    [
        ('{"answer": "A"}', "A"),
        ('{"answer": "B"}', "B"),
        ('{"answer": "C"}', "C"),
        ('{"answer": "D"}', "D"),
        ('{ "answer" : "c" }', "C"),
    ],
)
def test_valid_medqa_outputs(raw_output, expected):
    assert_valid_result(parse_generation(raw_output, "medqa_mcq"), expected)


@pytest.mark.parametrize(
    "raw_output",
    [
        "",
        "not json",
        '{"answer": "E"}',
        '{"answer": ""}',
        '{"decision": "yes"}',
        '{"answer": "A", "extra": "value"}',
        '{"answer": "A"} extra text',
        '{"answer": "A"} {"answer": "B"}',
        '{"answer": }',
        'Here is my answer: {"answer": "A"}',
        '{"answer":"A","answer":"B"}',
    ],
)
def test_invalid_medqa_outputs(raw_output):
    assert_invalid_result(parse_generation(raw_output, "medqa_mcq"))


@pytest.mark.parametrize(
    "raw_output, expected",
    [
        ('{"decision": "yes"}', "yes"),
        ('{"decision": "no"}', "no"),
        ('{"decision": "maybe"}', "maybe"),
        ('{ "decision" : "YES" }', "yes"),
        ('{ "decision" : "No" }', "no"),
    ],
)
def test_valid_pubmedqa_outputs(raw_output, expected):
    assert_valid_result(
        parse_generation(raw_output, "pubmedqa_evidence"),
        expected,
    )


@pytest.mark.parametrize(
    "raw_output",
    [
        "",
        "not json",
        '{"decision": "unknown"}',
        '{"decision": "positive"}',
        '{"decision": ""}',
        '{"answer": "A"}',
        '{"decision": "yes", "extra": "value"}',
        '{"decision": "yes"} extra text',
        '{"decision": "yes"} {"decision": "no"}',
        '{"decision": }',
        'The answer is {"decision": "yes"}',
    ],
)
def test_invalid_pubmedqa_outputs(raw_output):
    assert_invalid_result(
        parse_generation(raw_output, "pubmedqa_evidence")
    )


def test_parser_rejects_non_string_input_as_invalid():
    assert_invalid_result(parse_generation(None, "medqa_mcq"))


def test_parser_rejects_unknown_task():
    with pytest.raises(ValueError, match="Unsupported task_name"):
        parse_generation('{"answer":"A"}', "unknown")
