
"""Strict JSON output parsing for MedQA and PubMedQA."""

import json
from typing import Any


TASK_SCHEMAS = {
    "medqa_mcq": {
        "field": "answer",
        "valid_labels": {"A", "B", "C", "D"},
        "normalization": str.upper,
    },
    "pubmedqa_evidence": {
        "field": "decision",
        "valid_labels": {"yes", "no", "maybe"},
        "normalization": str.lower,
    },
}


class DuplicateJSONKeyError(ValueError):
    """Raised when a JSON object contains a duplicate key."""


def _reject_duplicate_keys(pairs):
    """Reject duplicate keys instead of silently keeping the last value."""
    result = {}

    for key, value in pairs:
        if key in result:
            raise DuplicateJSONKeyError(
                f"Duplicate JSON key: {key}"
            )
        result[key] = value

    return result


def _reject_nonstandard_constant(value):
    """Reject NaN and Infinity, which are not standard JSON values."""
    raise ValueError(f"Invalid JSON constant: {value}")


def _invalid_result(
    raw_generation: str,
    task_name: str,
    error: str,
) -> dict[str, Any]:
    """Return a consistent invalid prediction result."""
    return {
        "task_name": task_name,
        "prediction": None,
        "is_valid": False,
        "parse_error": error,
        "raw_generation": raw_generation,
    }


def parse_generation(
    raw_generation: str,
    task_name: str,
) -> dict[str, Any]:
    """
    Strictly parse one model response.

    Requirements:
    - Exactly one JSON object.
    - Exactly the expected schema key.
    - String label value.
    - Label must belong to the task's allowed label set.

    No Markdown removal, answer extraction, or response repair is performed.
    """

    if task_name not in TASK_SCHEMAS:
        raise ValueError(
            f"Unsupported task_name: {task_name}. "
            f"Expected one of {sorted(TASK_SCHEMAS)}."
        )

    if not isinstance(raw_generation, str):
        return _invalid_result(
            raw_generation=str(raw_generation),
            task_name=task_name,
            error="generation_not_string",
        )

    if not raw_generation.strip():
        return _invalid_result(
            raw_generation=raw_generation,
            task_name=task_name,
            error="empty_generation",
        )

    try:
        parsed = json.loads(
            raw_generation,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_nonstandard_constant,
        )
    except DuplicateJSONKeyError:
        return _invalid_result(
            raw_generation,
            task_name,
            "duplicate_json_key",
        )
    except json.JSONDecodeError:
        return _invalid_result(
            raw_generation,
            task_name,
            "invalid_json",
        )
    except ValueError:
        return _invalid_result(
            raw_generation,
            task_name,
            "nonstandard_json_value",
        )

    if not isinstance(parsed, dict):
        return _invalid_result(
            raw_generation,
            task_name,
            "json_top_level_not_object",
        )

    schema = TASK_SCHEMAS[task_name]
    expected_field = schema["field"]

    if set(parsed.keys()) != {expected_field}:
        return _invalid_result(
            raw_generation,
            task_name,
            "unexpected_json_schema",
        )

    value = parsed[expected_field]

    if not isinstance(value, str):
        return _invalid_result(
            raw_generation,
            task_name,
            "label_not_string",
        )

    normalized_prediction = schema["normalization"](value.strip())

    if normalized_prediction not in schema["valid_labels"]:
        return _invalid_result(
            raw_generation,
            task_name,
            "unsupported_label",
        )

    return {
        "task_name": task_name,
        "prediction": normalized_prediction,
        "is_valid": True,
        "parse_error": None,
        "raw_generation": raw_generation,
    }


def parse_prediction_records(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Parse generated evaluation records.

    Each record must contain task_name and raw_generation.
    Existing record fields are preserved.
    """
    if not records:
        raise ValueError("No prediction records were supplied.")

    parsed_records = []

    for index, record in enumerate(records):
        if "task_name" not in record:
            raise ValueError(
                f"Prediction record {index} has no task_name."
            )

        if "raw_generation" not in record:
            raise ValueError(
                f"Prediction record {index} has no raw_generation."
            )

        parsed = parse_generation(
            raw_generation=record["raw_generation"],
            task_name=record["task_name"],
        )

        parsed_records.append({
            **record,
            "prediction": parsed["prediction"],
            "is_valid": parsed["is_valid"],
            "parse_error": parsed["parse_error"],
        })

    return parsed_records
