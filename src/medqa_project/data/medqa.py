"""MedQA dataset schema normalization and validation."""

import hashlib
import json
from collections.abc import Mapping
from typing import Any

VALID_LABELS = {"A", "B", "C", "D"}
OPTION_KEYS = ("A", "B", "C", "D")


class MedQASchemaError(ValueError):
    """Raised when a MedQA record violates the expected schema."""


def _normalize_text(value: Any, field: str) -> str:
    """Normalize and validate a text field."""

    if not isinstance(value, str) or not value.strip():
        raise MedQASchemaError(f"{field} must be a non-empty string.")

    return " ".join(value.split())


def _normalize_options(options: Any) -> dict[str, str]:
    """Normalize four answer options into A/B/C/D format."""

    if isinstance(options, Mapping):
        normalized = {str(k).strip().upper(): v for k, v in options.items()}

        if set(normalized) != VALID_LABELS:
            raise MedQASchemaError(
                "Options must contain exactly A, B, C, and D."
            )

        return {
            label: _normalize_text(normalized[label], f"option {label}")
            for label in OPTION_KEYS
        }

    if isinstance(options, (list, tuple)) and len(options) == 4:
        return {
            label: _normalize_text(value, f"option {label}")
            for label, value in zip(OPTION_KEYS, options)
        }

    raise MedQASchemaError(
        "Options must be a four-element list or A/B/C/D mapping."
    )


def _match_answer(value: Any, options: dict[str, str]) -> str | None:
    """Resolve an answer label, zero-based index, or exact option text."""

    if isinstance(value, bool):
        return None

    if isinstance(value, int):
        if 0 <= value <= 3:
            return OPTION_KEYS[value]
        return None

    if not isinstance(value, str):
        return None

    normalized = value.strip()

    if normalized.upper() in VALID_LABELS:
        return normalized.upper()

    option_matches = [
        label
        for label, text in options.items()
        if " ".join(text.split()).casefold()
        == " ".join(normalized.split()).casefold()
    ]

    if len(option_matches) == 1:
        return option_matches[0]

    return None


def _get_field(row: Mapping[str, Any], aliases: tuple[str, ...]) -> Any:
    """Return the first available non-null field from known aliases."""

    for field in aliases:
        if field in row and row[field] is not None:
            return row[field]

    return None


def _stable_example_id(
    question: str,
    options: dict[str, str],
) -> str:
    """Generate a deterministic ID from question and options."""

    payload = json.dumps(
        {
            "question": question,
            "options": options,
        },
        sort_keys=True,
        separators=(",", ":"),
    )

    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def normalize_medqa_row(
    row: Mapping[str, Any],
    split: str | None = None,
) -> dict[str, Any]:
    """Normalize one MedQA source record into the project schema."""

    if not isinstance(row, Mapping):
        raise MedQASchemaError("MedQA record must be a mapping.")

    question_value = _get_field(
        row,
        ("question", "question_text", "query"),
    )

    question = _normalize_text(question_value, "question")

    options_value = _get_field(row, ("options", "choices"))
    options = _normalize_options(options_value)

    # In awinml/medqa, "answer" is the correct option text, while
    # "answer_idx" is the A/B/C/D label. Do not parse answer text as a label:
    # a legitimate answer string can itself be "A", "B", "C", or "D".
    answer_fields = (
        "answer_idx",
        "answer_label",
        "answer_key",
        "correct_answer",
    )

    resolved_labels = []

    for field in answer_fields:
        if field not in row or row[field] is None:
            continue

        resolved = _match_answer(row[field], options)

        if resolved is not None:
            resolved_labels.append((field, resolved))
        elif field in ("answer_idx", "answer_label", "answer_key"):
            raise MedQASchemaError(
                f"Could not resolve {field} into A/B/C/D."
            )

    if not resolved_labels:
        raise MedQASchemaError(
            "No valid correct answer label found."
        )

    labels = {label for _, label in resolved_labels}

    if len(labels) != 1:
        raise MedQASchemaError(
            f"Conflicting answer labels found: {resolved_labels}"
        )

    answer_label = resolved_labels[0][1]

    answer_text_value = _get_field(
        row,
        ("answer_text", "correct_answer_text", "explanation_answer"),
    )

    if answer_text_value is None:
        answer_text_value = row.get("answer")

    if answer_text_value is not None:
        answer_text = " ".join(str(answer_text_value).split())
    else:
        answer_text = options[answer_label]

    if split is not None:
        split = _normalize_text(split, "split")

    return {
        "example_id": _stable_example_id(question, options),
        "source": "medqa",
        "question": question,
        "options": options,
        "answer_text": answer_text,
        "answer_label": answer_label,
        "split": split,
    }


def validate_medqa_row(
    row: Mapping[str, Any],
    split: str | None = None,
) -> bool:
    """Validate a MedQA record without returning the normalized record."""

    normalize_medqa_row(row, split=split)
    return True
