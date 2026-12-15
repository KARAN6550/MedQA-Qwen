"""Tests for deterministic sampling, official PubMedQA splits, and leakage prevention."""

import pytest

from medqa_project.data.leakage import (
    DataLeakageError,
    assert_no_partition_overlap,
    filter_pubmedqa_expansion,
    normalize_question,
    normalized_question_hash,
    validate_medqa_splits,
    validate_pubmedqa_splits,
    validate_test_isolation,
)
from medqa_project.data.prepare import (
    create_official_pubmedqa_splits,
    deduplicate_medqa_training_records,
    interleave_sft_records,
    stratified_sample,
)


def make_labelled_records(count=90):
    """Return synthetic records with three balanced labels."""
    labels = ("yes", "no", "maybe")
    return [
        {
            "example_id": f"record_{index:04d}",
            "question": f"Unique research question number {index}?",
            "label": labels[index % len(labels)],
        }
        for index in range(count)
    ]


def make_pubmedqa_record(index, label="yes"):
    """Create one minimal normalized PubMedQA record."""
    return {
        "example_id": f"pubmed_{index:04d}",
        "pmid": str(100000 + index),
        "question": f"Does study {index} support the measured outcome?",
        "context": f"Abstract context for study {index}.",
        "final_decision": label,
    }


def test_medqa_dedup_collapses_identical_question_option_target_rows():
    first = {
        "example_id": "same_1",
        "question": "Same question?",
        "options": {"A": "One", "B": "Two", "C": "Three", "D": "Four"},
        "answer_label": "A",
        "answer_text": "One",
    }
    duplicate = dict(first)
    duplicate["example_id"] = "same_2"
    unique = {
        "example_id": "unique",
        "question": "Different question?",
        "options": {"A": "One", "B": "Two", "C": "Three", "D": "Four"},
        "answer_label": "B",
        "answer_text": "Two",
    }

    retained, audit = deduplicate_medqa_training_records(
        [first, duplicate, unique]
    )

    assert [record["example_id"] for record in retained] == ["same_1", "unique"]
    assert audit["identical_duplicate_groups_collapsed"] == 1
    assert audit["identical_duplicate_rows_removed"] == 1
    assert audit["conflicting_records_excluded"] == 0


def test_medqa_dedup_excludes_all_conflicting_question_variants():
    first = {
        "example_id": "variant_1",
        "question": "Same clinical question?",
        "options": {
            "A": "Pulmonary valve",
            "B": "Cardiac septum",
            "C": "Coronary artery",
            "D": "Cardiac conduction system",
        },
        "answer_label": "D",
        "answer_text": "Cardiac conduction system",
    }
    second = {
        "example_id": "variant_2",
        "question": "  SAME CLINICAL QUESTION?  ",
        "options": {
            "A": "Pulmonary valve",
            "B": "Cardiac septum",
            "C": "Cardiac conduction system",
            "D": "Temporal artery",
        },
        "answer_label": "A",
        "answer_text": "Pulmonary valve",
    }
    unique = {
        "example_id": "unique",
        "question": "A separate clinical question?",
        "options": {"A": "One", "B": "Two", "C": "Three", "D": "Four"},
        "answer_label": "C",
        "answer_text": "Three",
    }

    retained, audit = deduplicate_medqa_training_records(
        [first, second, unique]
    )

    assert [record["example_id"] for record in retained] == ["unique"]
    assert audit["conflicting_question_groups_excluded"] == 1
    assert audit["conflicting_records_excluded"] == 2
    assert audit["conflicting_groups"][0]["example_ids"] == [
        "variant_1",
        "variant_2",
    ]


def test_stratified_sample_has_requested_size_and_label_proportions():
    records = make_labelled_records(90)

    selected = stratified_sample(
        records,
        sample_size=30,
        label_field="label",
        seed=42,
    )

    assert len(selected) == 30
    assert len({record["example_id"] for record in selected}) == 30
    assert {
        label: sum(record["label"] == label for record in selected)
        for label in ("yes", "no", "maybe")
    } == {"yes": 10, "no": 10, "maybe": 10}


def test_stratified_sample_is_deterministic_for_same_seed():
    records = make_labelled_records(90)

    first = stratified_sample(
        records,
        sample_size=30,
        label_field="label",
        seed=19,
    )
    second = stratified_sample(
        records,
        sample_size=30,
        label_field="label",
        seed=19,
    )

    assert [row["example_id"] for row in first] == [
        row["example_id"] for row in second
    ]


def test_stratified_sample_rejects_duplicate_example_ids():
    records = make_labelled_records(6)
    records[1]["example_id"] = records[0]["example_id"]

    with pytest.raises(ValueError, match="Duplicate example ID"):
        stratified_sample(
            records,
            sample_size=3,
            label_field="label",
            seed=42,
        )


def test_interleave_sft_records_preserves_all_rows_and_is_deterministic():
    medqa = [
        {"example_id": f"medqa_{index}", "source": "medqa"}
        for index in range(9)
    ]
    pubmedqa = [
        {"example_id": f"pubmedqa_{index}", "source": "pubmedqa"}
        for index in range(2)
    ]

    first = interleave_sft_records(medqa, pubmedqa, seed=42)
    second = interleave_sft_records(medqa, pubmedqa, seed=42)

    assert len(first) == len(medqa) + len(pubmedqa)
    assert sorted(row["example_id"] for row in first) == sorted(
        [row["example_id"] for row in medqa + pubmedqa]
    )
    assert [row["example_id"] for row in first] == [
        row["example_id"] for row in second
    ]


def test_question_normalization_and_hash_are_stable():
    first = "Does this treatment improve survival?"
    equivalent = "  DOES THIS TREATMENT IMPROVE SURVIVAL?  "

    assert normalize_question(first) == normalize_question(equivalent)
    assert normalized_question_hash(first) == normalized_question_hash(
        equivalent
    )


def test_assert_no_partition_overlap_accepts_clean_ids():
    partitions = {
        "train": [{"example_id": "train_1"}, {"example_id": "train_2"}],
        "validation": [{"example_id": "validation_1"}],
        "test": [{"example_id": "test_1"}],
    }

    assert assert_no_partition_overlap(partitions, field="example_id")


def test_assert_no_partition_overlap_rejects_cross_partition_duplicates():
    partitions = {
        "train": [{"example_id": "duplicate_id"}],
        "test": [{"example_id": "duplicate_id"}],
    }

    with pytest.raises(DataLeakageError, match="leakage detected"):
        assert_no_partition_overlap(partitions, field="example_id")


def test_validate_medqa_splits_accepts_disjoint_questions():
    train = [{"question": "Question about condition one"}]
    validation = [{"question": "Question about condition two"}]
    test = [{"question": "Question about condition three"}]

    assert validate_medqa_splits(train, validation, test)


def test_validate_medqa_splits_rejects_normalized_question_overlap():
    train = [{"question": "Does this treatment improve survival?"}]
    validation = [{"question": "  DOES THIS TREATMENT IMPROVE SURVIVAL?  "}]
    test = [{"question": "A different test question?"}]

    with pytest.raises(DataLeakageError, match="question_hash leakage"):
        validate_medqa_splits(train, validation, test)


def test_validate_pubmedqa_splits_accepts_disjoint_partitions():
    sft = [make_pubmedqa_record(1)]
    dpo = [make_pubmedqa_record(2, "no")]
    dev = [make_pubmedqa_record(3, "maybe")]
    test = [make_pubmedqa_record(4)]

    assert validate_pubmedqa_splits(sft, dpo, dev, test)


@pytest.mark.parametrize(
    "duplicate_field",
    ["example_id", "pmid", "question"],
)
def test_validate_pubmedqa_splits_rejects_overlap(duplicate_field):
    sft_record = make_pubmedqa_record(1)
    dpo_record = make_pubmedqa_record(2, "no")
    dpo_record[duplicate_field] = sft_record[duplicate_field]

    with pytest.raises(DataLeakageError):
        validate_pubmedqa_splits(
            sft=[sft_record],
            dpo=[dpo_record],
            dev=[make_pubmedqa_record(3, "maybe")],
            test=[make_pubmedqa_record(4)],
        )


def test_validate_test_isolation_accepts_disjoint_training_pools():
    test = [make_pubmedqa_record(1)]
    pools = {
        "sft": [make_pubmedqa_record(2)],
        "dpo": [make_pubmedqa_record(3, "no")],
        "dev": [make_pubmedqa_record(4, "maybe")],
    }

    assert validate_test_isolation(test, pools)


def test_validate_test_isolation_rejects_duplicate_test_id_in_pool():
    test = [make_pubmedqa_record(1)]
    pools = {"sft": [make_pubmedqa_record(2)]}
    pools["sft"][0]["example_id"] = test[0]["example_id"]

    with pytest.raises(DataLeakageError, match="ID leakage"):
        validate_test_isolation(test, pools)


def test_validate_test_isolation_rejects_duplicate_test_question_in_pool():
    test = [make_pubmedqa_record(1)]
    pools = {"sft": [make_pubmedqa_record(2)]}
    pools["sft"][0]["question"] = test[0]["question"].upper()

    with pytest.raises(DataLeakageError, match="question leakage"):
        validate_test_isolation(test, pools)


def test_filter_pubmedqa_expansion_removes_existing_pqa_l_pmids():
    pqa_l = [make_pubmedqa_record(1)]
    expansion = [
        {"pmid": pqa_l[0]["pmid"], "example_id": "already_in_pqa_l"},
        {"pmid": "999999", "example_id": "new_record"},
    ]

    filtered = filter_pubmedqa_expansion(expansion, pqa_l)

    assert [record["example_id"] for record in filtered] == ["new_record"]



def make_raw_pqa_l_records(count=1000):
    """Create insertion-ordered synthetic PQA-L source records."""
    labels = ("yes", "no", "maybe")
    return {
        str(100000 + index): {
            "question": f"Does synthetic PubMedQA study {index} support the outcome?",
            "context": [f"Abstract context for study {index}."],
            "long_answer": f"Reference conclusion for study {index}.",
            "final_decision": labels[index % len(labels)],
        }
        for index in range(count)
    }


def test_official_pubmedqa_fold_has_expected_partition_sizes():
    splits = create_official_pubmedqa_splits(
        make_raw_pqa_l_records(),
        fold=0,
        seed=0,
    )

    assert len(splits["train"]) == 450
    assert len(splits["dev"]) == 50
    assert len(splits["test"]) == 500


def test_official_pubmedqa_fold_is_deterministic():
    records = make_raw_pqa_l_records()

    first = create_official_pubmedqa_splits(records, fold=0, seed=0)
    second = create_official_pubmedqa_splits(records, fold=0, seed=0)

    for partition in ("train", "dev", "test"):
        assert [row["example_id"] for row in first[partition]] == [
            row["example_id"] for row in second[partition]
        ]


def test_official_pubmedqa_partitions_are_disjoint_and_complete():
    splits = create_official_pubmedqa_splits(
        make_raw_pqa_l_records(),
        fold=0,
        seed=0,
    )

    ids = {
        partition: {row["example_id"] for row in rows}
        for partition, rows in splits.items()
    }

    assert ids["train"].isdisjoint(ids["dev"])
    assert ids["train"].isdisjoint(ids["test"])
    assert ids["dev"].isdisjoint(ids["test"])
    assert len(ids["train"] | ids["dev"] | ids["test"]) == 1000


def test_official_pubmedqa_partitions_have_all_three_labels():
    splits = create_official_pubmedqa_splits(
        make_raw_pqa_l_records(),
        fold=0,
        seed=0,
    )

    for rows in splits.values():
        distribution = {
            label: sum(row["final_decision"] == label for row in rows)
            for label in ("yes", "no", "maybe")
        }
        assert all(distribution[label] > 0 for label in distribution)
