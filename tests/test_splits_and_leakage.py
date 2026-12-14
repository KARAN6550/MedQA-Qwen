
"""Tests for deterministic dataset splits and data leakage prevention."""

import pytest

from medqa_project.data.pubmedqa import (
    create_official_pubmedqa_splits,
)
from medqa_project.data.leakage import assert_no_leakage


def make_pubmedqa_records():
    """Create 1,000 synthetic records with balanced labels."""

    labels = ["yes", "no", "maybe"]
    records = []

    for index in range(1000):
        records.append({
            "pubid": str(100000 + index),
            "example_id": f"pubmedqa_{index:04d}",
            "question": (
                f"Does intervention {index} improve the measured outcome?"
            ),
            "context": [f"Synthetic abstract context {index}."],
            "final_decision": labels[index % len(labels)],
        })

    return records


def get_partition_ids(splits):
    """Extract example IDs from each partition."""

    return {
        partition: {
            record["example_id"]
            for record in records
        }
        for partition, records in splits.items()
    }


def test_pubmedqa_split_has_expected_sizes():
    records = make_pubmedqa_records()

    splits = create_official_pubmedqa_splits(
        records,
        seed=0,
        fold=0,
    )

    assert len(splits["train"]) == 450
    assert len(splits["dev"]) == 50
    assert len(splits["test"]) == 500


def test_pubmedqa_split_is_deterministic():
    records = make_pubmedqa_records()

    first = create_official_pubmedqa_splits(
        records,
        seed=0,
        fold=0,
    )

    second = create_official_pubmedqa_splits(
        records,
        seed=0,
        fold=0,
    )

    first_ids = get_partition_ids(first)
    second_ids = get_partition_ids(second)

    assert first_ids == second_ids


def test_pubmedqa_partitions_are_disjoint():
    records = make_pubmedqa_records()

    splits = create_official_pubmedqa_splits(
        records,
        seed=0,
        fold=0,
    )

    train_ids = {
        record["example_id"] for record in splits["train"]
    }
    dev_ids = {
        record["example_id"] for record in splits["dev"]
    }
    test_ids = {
        record["example_id"] for record in splits["test"]
    }

    assert train_ids.isdisjoint(dev_ids)
    assert train_ids.isdisjoint(test_ids)
    assert dev_ids.isdisjoint(test_ids)

    assert len(train_ids | dev_ids | test_ids) == 1000


def test_leakage_checker_accepts_clean_partitions():
    partitions = {
        "medqa_train": [
            {
                "example_id": "m1",
                "question": "Question about condition one",
            },
        ],
        "medqa_validation": [
            {
                "example_id": "m2",
                "question": "Question about condition two",
            },
        ],
        "medqa_test": [
            {
                "example_id": "m3",
                "question": "Question about condition three",
            },
        ],
    }

    assert_no_leakage(partitions)


def test_leakage_checker_rejects_duplicate_ids():
    partitions = {
        "train": [
            {
                "example_id": "duplicate_id",
                "question": "First question",
            },
        ],
        "test": [
            {
                "example_id": "duplicate_id",
                "question": "Second question",
            },
        ],
    }

    with pytest.raises((ValueError, AssertionError)):
        assert_no_leakage(partitions)


def test_leakage_checker_rejects_duplicate_questions():
    partitions = {
        "train": [
            {
                "example_id": "train_1",
                "question": "Does this treatment improve survival?",
            },
        ],
        "test": [
            {
                "example_id": "test_1",
                "question": "  DOES THIS TREATMENT IMPROVE SURVIVAL?  ",
            },
        ],
    }

    with pytest.raises((ValueError, AssertionError)):
        assert_no_leakage(partitions)


def test_leakage_checker_rejects_duplicate_pubmed_ids():
    partitions = {
        "pubmedqa_sft": [
            {
                "example_id": "sft_1",
                "pubid": "12345",
                "question": "Question one",
            },
        ],
        "pubmedqa_dpo": [
            {
                "example_id": "dpo_1",
                "pubid": "12345",
                "question": "Question two",
            },
        ],
    }

    with pytest.raises((ValueError, AssertionError)):
        assert_no_leakage(partitions)
