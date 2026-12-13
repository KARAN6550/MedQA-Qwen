"""Dataset leakage detection and partition integrity checks."""

import hashlib
import unicodedata
from collections.abc import Mapping, Sequence
from typing import Any


class DataLeakageError(ValueError):
    """Raised when dataset leakage is detected."""


def normalize_question(question: str) -> str:
    """Normalize question text for duplicate detection."""

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be a non-empty string.")

    normalized = unicodedata.normalize("NFKC", question)
    normalized = normalized.casefold()

    return " ".join(normalized.split())


def normalized_question_hash(question: str) -> str:
    """Generate a deterministic SHA256 question fingerprint."""

    normalized = normalize_question(question)

    return hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()


def _get_unique_values(
    records: Sequence[Mapping[str, Any]],
    field: str,
    partition_name: str,
) -> set[str]:
    """Extract unique non-empty identifiers from records."""

    values = []

    for record in records:
        value = record.get(field)

        if value is None:
            continue

        value = str(value).strip()

        if value:
            values.append(value)

    if len(values) != len(set(values)):
        raise DataLeakageError(
            f"Duplicate {field} detected within {partition_name}."
        )

    return set(values)


def assert_no_partition_overlap(
    partitions: Mapping[str, Sequence[Mapping[str, Any]]],
    field: str,
) -> bool:
    """Verify that a field does not overlap between partitions."""

    seen = {}

    for partition_name, records in partitions.items():
        values = _get_unique_values(
            records,
            field,
            partition_name,
        )

        for value in values:
            if value in seen:
                raise DataLeakageError(
                    f"{field} leakage detected between "
                    f"{seen[value]} and {partition_name}: {value}"
                )

            seen[value] = partition_name

    return True


def validate_medqa_splits(
    train: Sequence[Mapping[str, Any]],
    validation: Sequence[Mapping[str, Any]],
    test: Sequence[Mapping[str, Any]],
) -> bool:
    """Check for duplicate MedQA questions across official splits."""

    partitions = {
        "train": train,
        "validation": validation,
        "test": test,
    }

    questions = {}

    for name, records in partitions.items():
        questions[name] = [
            {
                "question_hash": normalized_question_hash(
                    record["question"]
                )
            }
            for record in records
        ]

    return assert_no_partition_overlap(
        questions,
        field="question_hash",
    )


def validate_pubmedqa_splits(
    sft: Sequence[Mapping[str, Any]],
    dpo: Sequence[Mapping[str, Any]],
    dev: Sequence[Mapping[str, Any]],
    test: Sequence[Mapping[str, Any]],
) -> bool:
    """Check PubMedQA PMID, ID and question-hash separation."""

    partitions = {
        "sft": sft,
        "dpo": dpo,
        "dev": dev,
        "test": test,
    }

    normalized_partitions = {}

    for name, records in partitions.items():
        normalized_partitions[name] = [
            {
                "example_id": str(record["example_id"]),
                "pmid": record.get("pmid"),
                "question_hash": normalized_question_hash(
                    record["question"]
                ),
            }
            for record in records
        ]

    for field in ("example_id", "pmid", "question_hash"):
        assert_no_partition_overlap(
            normalized_partitions,
            field,
        )

    return True


def validate_test_isolation(
    test_records: Sequence[Mapping[str, Any]],
    training_pools: Mapping[
        str, Sequence[Mapping[str, Any]]
    ],
) -> bool:
    """Verify test examples never enter training or selection pools."""

    test_ids = _get_unique_values(
        test_records,
        "example_id",
        "test",
    )

    test_hashes = {
        normalized_question_hash(record["question"])
        for record in test_records
    }

    if len(test_hashes) != len(test_records):
        raise DataLeakageError(
            "Duplicate questions detected within the test set."
        )

    for pool_name, records in training_pools.items():
        pool_ids = _get_unique_values(
            records,
            "example_id",
            pool_name,
        )

        overlapping_ids = test_ids.intersection(pool_ids)

        if overlapping_ids:
            raise DataLeakageError(
                f"Test example ID leakage into {pool_name}: "
                f"{sorted(overlapping_ids)[:5]}"
            )

        pool_hashes = {
            normalized_question_hash(record["question"])
            for record in records
        }

        overlapping_hashes = test_hashes.intersection(pool_hashes)

        if overlapping_hashes:
            raise DataLeakageError(
                f"Test question leakage into {pool_name}."
            )

    return True


def filter_pubmedqa_expansion(
    expansion_records: Sequence[Mapping[str, Any]],
    pqa_l_records: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Remove PQA-A/PQA-U records whose PMID exists in PQA-L."""

    pqa_l_pmids = {
        str(record["pmid"]).strip()
        for record in pqa_l_records
        if record.get("pmid") is not None
    }

    filtered = []

    for record in expansion_records:
        pmid = record.get("pmid")

        if pmid is None:
            raise DataLeakageError(
                "Expansion record is missing PMID."
            )

        if str(pmid).strip() not in pqa_l_pmids:
            filtered.append(dict(record))

    return filtered
