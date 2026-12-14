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



def _official_label_stratified_folds(
    dataset: Mapping[str, Mapping[str, Any]],
    fold_count: int,
    rng: Any,
) -> list[dict[str, dict[str, Any]]]:
    """Reproduce PubMedQA's preprocess/split_dataset.py splitting logic."""
    import math

    if fold_count < 2:
        raise ValueError("fold_count must be at least 2.")

    label_to_pmids = {"yes": [], "no": [], "maybe": []}
    for pmid, record in dataset.items():
        label = str(record.get("final_decision", "")).strip().lower()
        if label not in VALID_DECISIONS:
            raise PubMedQASchemaError(
                f"Invalid PubMedQA decision for PMID {pmid}: {label!r}"
            )
        label_to_pmids[label].append(str(pmid))

    label_to_folds: dict[str, list[list[str]]] = {}
    for label, pmids in label_to_pmids.items():
        pmids = list(pmids)
        rng.shuffle(pmids)
        per_fold = math.ceil(len(pmids) / fold_count)
        label_to_folds[label] = [
            (
                pmids[index * per_fold : (index + 1) * per_fold]
                if index < fold_count - 1
                else pmids[index * per_fold :]
            )
            for index in range(fold_count)
        ]

    output: list[dict[str, dict[str, Any]]] = []
    for fold_index in range(fold_count):
        fold_pmids = []
        for label in ("yes", "no", "maybe"):
            fold_pmids.extend(label_to_folds[label][fold_index])
        output.append({
            pmid: dict(dataset[pmid])
            for pmid in fold_pmids
        })

    # The upstream script moves one randomly selected example from each
    # earlier fold into the final fold when the first and last sizes differ.
    if len(output[-1]) != len(output[0]):
        for index in range(fold_count - 1):
            if not output[index]:
                raise ValueError("Cannot balance an empty PubMedQA fold.")
            selected_pmid = rng.choice(list(output[index]))
            output[-1][selected_pmid] = output[index].pop(selected_pmid)

    return output


def create_official_pubmedqa_splits(
    dataset: Mapping[str, Mapping[str, Any]],
    fold: int = 0,
    seed: int = 0,
) -> dict[str, list[dict[str, Any]]]:
    """
    Reproduce the official PQA-L 500-test / 500-CV / 10-fold split.

    The same seeded random generator is carried across both split stages,
    matching the order of operations in the official preprocessing script.
    Returned rows are normalized project source records with split labels.
    """
    if not isinstance(dataset, Mapping) or not dataset:
        raise ValueError("PQA-L dataset must be a non-empty PMID mapping.")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer.")
    if isinstance(fold, bool) or not isinstance(fold, int) or not 0 <= fold < 10:
        raise ValueError("fold must be an integer from 0 through 9.")

    normalized_source: dict[str, dict[str, Any]] = {}
    for pmid, record in dataset.items():
        key = str(pmid).strip()
        if not key:
            raise ValueError("PQA-L contains an empty PMID.")
        if key in normalized_source:
            raise ValueError(f"Duplicate PMID in PQA-L: {key}")
        if not isinstance(record, Mapping):
            raise ValueError(f"PQA-L record {key} must be a mapping.")
        normalized_source[key] = dict(record)

    rng = __import__("random").Random(seed)

    # First official split: 500-example CV pool and 500-example test set.
    cv_pool, held_out_test = _official_label_stratified_folds(
        normalized_source,
        fold_count=2,
        rng=rng,
    )

    # Second official split: ten folds over the CV pool.
    folds = _official_label_stratified_folds(
        cv_pool,
        fold_count=10,
        rng=rng,
    )

    train_source: dict[str, dict[str, Any]] = {}
    for index, fold_records in enumerate(folds):
        if index != fold:
            train_source.update(fold_records)

    dev_source = folds[fold]

    def normalize_partition(
        rows: Mapping[str, Mapping[str, Any]],
        partition_name: str,
    ) -> list[dict[str, Any]]:
        result = [
            normalize_pubmedqa_row(
                row,
                split=partition_name,
                source_id=pmid,
            )
            for pmid, row in rows.items()
        ]
        return result

    return {
        "train": normalize_partition(train_source, "train"),
        "dev": normalize_partition(dev_source, "dev"),
        "test": normalize_partition(held_out_test, "test"),
    }
