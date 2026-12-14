
"""Tests for strict MedQA and PubMedQA model-output parsing."""

import pytest

from medqa_project.evaluation.parse import (
    parse_medqa_output,
    parse_pubmedqa_output,
)


def assert_valid_result(result, expected_label):
    """Validate the common parser result structure."""

    assert result["is_valid"] is True
    assert result["prediction"] == expected_label
    assert result["error"] is None


def assert_invalid_result(result):
    """Check that invalid outputs are explicitly rejected."""

    assert result["is_valid"] is False
    assert result["prediction"] is None
    assert result["error"]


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
    result = parse_medqa_output(raw_output)
    assert_valid_result(result, expected)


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
    ],
)
def test_invalid_medqa_outputs(raw_output):
    result = parse_medqa_output(raw_output)
    assert_invalid_result(result)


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
    result = parse_pubmedqa_output(raw_output)
    assert_valid_result(result, expected)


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
    result = parse_pubmedqa_output(raw_output)
    assert_invalid_result(result)


def test_parser_rejects_non_string_input():
    with pytest.raises((TypeError, ValueError)):
        parse_medqa_output(None)

    with pytest.raises((TypeError, ValueError)):
        parse_pubmedqa_output(None)
