"""PubMedQA dataset schema normalization and validation."""

import hashlib
import json
from collections.abc import Mapping
from typing import Any


VALID_DECISIONS = {"yes", "no", "maybe"}


class PubMedQASchemaError(ValueError):
    """Raised when a PubMedQA record violates the expected schema."""


def _get_field(
    row: Mapping[str, Any],
    aliases: tuple[str, ...],
) -> Any:
    """Retrieve a field using case-insensitive aliases."""

    normalized = {str(key).casefold(): value for key, value in row.items()}

    for alias in aliases:
        value = normalized.get(alias.casefold())

        if value is not None:
            return value

    return None


def _normalize_text(value: Any, field: str) -> str:
    """Normalize and validate a text field."""

    if isinstance(value, str):
        text = value

    elif isinstance(value, (list, tuple)):
        if not value or not all(isinstance(item, str) for item in value):
            raise PubMedQASchemaError(
                f"{field} must contain only non-empty text values."
            )

        text = " ".join(value)

    else:
        raise PubMedQASchemaError(
            f"{field} must be a string or a list of strings."
        )

    text = " ".join(text.split())

    if not text:
        raise PubMedQASchemaError(f"{field} cannot be empty.")

    return text


def _stable_example_id(question: str, context: str) -> str:
    """Generate a deterministic ID when no source ID is available."""

    payload = json.dumps(
        {"question": question, "context": context},
        sort_keys=True,
        separators=(",", ":"),
    )

    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def normalize_pubmedqa_row(
    row: Mapping[str, Any],
    split: str | None = None,
    source_id: str | None = None,
) -> dict[str, Any]:
    """Normalize one PubMedQA source record."""

    if not isinstance(row, Mapping):
        raise PubMedQASchemaError(
            "PubMedQA record must be a mapping."
        )

    question_value = _get_field(
        row,
        ("question", "QUESTION"),
    )

    question = _normalize_text(question_value, "question")

    context_value = _get_field(
        row,
        ("context", "contexts", "abstract", "abstract_text"),
    )

    context = _normalize_text(context_value, "context")

    decision_value = _get_field(
        row,
        ("final_decision", "decision", "label"),
    )

    if not isinstance(decision_value, str):
        raise PubMedQASchemaError(
            "Missing or invalid final_decision."
        )

    decision = decision_value.strip().lower()

    if decision not in VALID_DECISIONS:
        raise PubMedQASchemaError(
            f"Invalid PubMedQA decision: {decision!r}"
        )

    source_identifier = source_id or _get_field(
        row,
        ("pubid", "pmid", "source_id", "id"),
    )

    if source_identifier is not None:
        source_identifier = str(source_identifier).strip()

        if not source_identifier:
            raise PubMedQASchemaError("Source ID cannot be empty.")

    example_id = (
        source_identifier
        if source_identifier
        else _stable_example_id(question, context)
    )

    long_answer_value = _get_field(
        row,
        ("long_answer", "LONG_ANSWER"),
    )

    long_answer = (
        " ".join(str(long_answer_value).split())
        if long_answer_value is not None
        else None
    )

    if split is not None:
        split = _normalize_text(split, "split")

    return {
        "example_id": example_id,
        "pmid": source_identifier,
        "source": "pubmedqa_pqa_l",
        "question": question,
        "context": context,
        "long_answer": long_answer,
        "final_decision": decision,
        "split": split,
    }


def validate_pubmedqa_row(
    row: Mapping[str, Any],
    split: str | None = None,
    source_id: str | None = None,
) -> bool:
    """Validate a PubMedQA record."""

    normalize_pubmedqa_row(
        row,
        split=split,
        source_id=source_id,
    )

    return True


