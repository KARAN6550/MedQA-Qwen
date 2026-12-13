"""Canonical prompt templates for MedQA and PubMedQA."""

import json
from collections.abc import Mapping
from typing import Any


SYSTEM_PROMPT = (
    "You are answering medical and biomedical questions for a research "
    "benchmark. This is not a clinical consultation. Do not provide "
    "patient-specific diagnosis or treatment advice. Use only the "
    "information provided when context is supplied. Do not make "
    "unsupported claims or express unsupported certainty. Return exactly "
    "one valid JSON object matching the requested schema. Do not include "
    "additional prose, markdown, or explanations outside the JSON object."
)


VALID_MEDQA_LABELS = {"A", "B", "C", "D"}
VALID_PUBMEDQA_LABELS = {"yes", "no", "maybe"}


def _validate_text(value: Any, field: str) -> str:
    """Validate and normalize a required text field."""

    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string.")

    return " ".join(value.split())


def build_medqa_messages(
    question: str,
    options: Mapping[str, str],
) -> list[dict[str, str]]:
    """Build the canonical MedQA multiple-choice prompt."""

    question = _validate_text(question, "question")

    if not isinstance(options, Mapping):
        raise ValueError("options must be a mapping.")

    normalized_options = {
        str(key).strip().upper(): value
        for key, value in options.items()
    }

    if set(normalized_options) != VALID_MEDQA_LABELS:
        raise ValueError("MedQA requires exactly options A, B, C, and D.")

    formatted_options = []

    for label in ("A", "B", "C", "D"):
        option_text = _validate_text(
            normalized_options[label],
            f"option {label}",
        )
        formatted_options.append(f"{label}. {option_text}")

    user_prompt = (
        "Answer the following medical multiple-choice research question.\n\n"
        f"Question:\n{question}\n\n"
        "Options:\n"
        + "\n".join(formatted_options)
        + "\n\nSelect exactly one correct option: A, B, C, or D.\n"
        'Return JSON using this schema: {"answer": "C"}.'
    )

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def build_pubmedqa_messages(
    question: str,
    context: str,
) -> list[dict[str, str]]:
    """Build the canonical PubMedQA evidence-based prompt."""

    question = _validate_text(question, "question")
    context = _validate_text(context, "context")

    user_prompt = (
        "Answer the following biomedical research question using "
        "only the provided abstract/context.\n\n"
        f"Research question:\n{question}\n\n"
        f"Abstract/context:\n{context}\n\n"
        "Determine whether the provided evidence supports a yes, no, "
        "or maybe decision.\n"
        "Use exactly one of these labels: yes, no, or maybe.\n"
        'Return JSON using this schema: {"decision": "yes"}.'
    )

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def format_medqa_target(answer_label: str) -> str:
    """Format the expected MedQA answer as a JSON string."""

    if not isinstance(answer_label, str):
        raise ValueError("answer_label must be a string.")

    label = answer_label.strip().upper()

    if label not in VALID_MEDQA_LABELS:
        raise ValueError(f"Invalid MedQA answer label: {answer_label}")

    return json.dumps(
        {"answer": label},
        separators=(",", ":"),
    )


def format_pubmedqa_target(decision: str) -> str:
    """Format the expected PubMedQA decision as a JSON string."""

    if not isinstance(decision, str):
        raise ValueError("decision must be a string.")

    label = decision.strip().lower()

    if label not in VALID_PUBMEDQA_LABELS:
        raise ValueError(f"Invalid PubMedQA decision: {decision}")

    return json.dumps(
        {"decision": label},
        separators=(",", ":"),
    )
