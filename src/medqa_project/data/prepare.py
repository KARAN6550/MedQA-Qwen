"""Dataset preparation, official splitting, and JSONL utilities."""

import hashlib
import json
import math
import os
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .download import clone_git_repository, load_huggingface_dataset
from .dpo_pairs import build_dpo_pairs
from .leakage import (
    normalized_question_hash,
    validate_medqa_splits,
    validate_pubmedqa_splits,
    validate_test_isolation,
)
from .medqa import normalize_medqa_row
from .prompts import (
    build_medqa_messages,
    build_pubmedqa_messages,
    format_medqa_target,
    format_pubmedqa_target,
)
from .pubmedqa import normalize_pubmedqa_row

MEDQA_TASK_NAME = "medqa_mcq"
PUBMEDQA_TASK_NAME = "pubmedqa_evidence"
PUBMEDQA_LABELS = ("yes", "no", "maybe")


class DataPreparationError(ValueError):
    """Raised when dataset preparation fails."""


def create_official_pubmedqa_splits(
    records: Mapping[str, Mapping[str, Any]],
    fold: int = 0,
    seed: int = 0,
    n_folds: int = 10,
) -> dict[str, list[dict[str, Any]]]:
    """Reproduce the official PubMedQA PQA-L split_dataset.py procedure.

    The official script first divides PQA-L into a held-out test set and
    a cross-validation pool. It then divides the cross-validation pool
    into label-stratified folds and uses all folds except the selected
    fold for training. The original script uses Python's random module
    seeded with 0, labels in yes/no/maybe order, and ceil-sized chunks.

    The returned mapping contains train, dev, and test lists. Input
    mapping insertion order is retained because it affects the official
    script's seeded shuffle sequence.
    """
    if not isinstance(records, Mapping) or not records:
        raise DataPreparationError("PQA-L records must be a non-empty mapping.")

    if isinstance(fold, bool) or not isinstance(fold, int):
        raise DataPreparationError("fold must be an integer.")
    if isinstance(n_folds, bool) or not isinstance(n_folds, int) or n_folds < 2:
        raise DataPreparationError("n_folds must be an integer of at least 2.")
    if not 0 <= fold < n_folds:
        raise DataPreparationError(f"fold must be between 0 and {n_folds - 1}.")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise DataPreparationError("seed must be a non-negative integer.")

    dataset: dict[str, dict[str, Any]] = {}
    for raw_id, raw_record in records.items():
        pmid = str(raw_id).strip()
        if not pmid or pmid in dataset:
            raise DataPreparationError(f"Invalid or duplicate PMID: {raw_id!r}")
        if not isinstance(raw_record, Mapping):
            raise DataPreparationError(f"PQA-L record {pmid} is not a mapping.")

        normalized = normalize_pubmedqa_row(
            raw_record,
            source_id=pmid,
        )
        dataset[pmid] = normalized

    rng = random.Random(seed)

    def official_split(
        subset: Mapping[str, Mapping[str, Any]],
        number_of_folds: int,
    ) -> list[dict[str, dict[str, Any]]]:
        label_to_pmids: dict[str, list[str]] = {
            label: [] for label in PUBMEDQA_LABELS
        }

        for pmid, info in subset.items():
            label = info["final_decision"]
            if label not in label_to_pmids:
                raise DataPreparationError(
                    f"Unsupported PubMedQA decision for PMID {pmid}: {label!r}"
                )
            label_to_pmids[label].append(pmid)

        split_by_label: dict[str, list[list[str]]] = {}
        for label in PUBMEDQA_LABELS:
            pmids = label_to_pmids[label]
            rng.shuffle(pmids)
            chunk_size = math.ceil(len(pmids) / number_of_folds)

            chunks = []
            for index in range(number_of_folds):
                start = index * chunk_size
                end = None if index == number_of_folds - 1 else (index + 1) * chunk_size
                chunks.append(pmids[start:end])
            split_by_label[label] = chunks

        output: list[dict[str, dict[str, Any]]] = []
        for index in range(number_of_folds):
            # Matches the official script's yes/no/maybe concatenation order.
            selected_pmids = [
                pmid
                for label in PUBMEDQA_LABELS
                for pmid in split_by_label[label][index]
            ]
            output.append({
                pmid: dict(subset[pmid])
                for pmid in selected_pmids
            })

        # Match the official script's balancing rule: move one randomly
        # selected record from each earlier fold into the last fold when
        # the last fold is smaller than the first.
        if len(output[-1]) != len(output[0]):
            for index in range(number_of_folds - 1):
                if not output[index]:
                    raise DataPreparationError(
                        "Official PubMedQA fold balancing encountered an empty fold."
                    )
                selected_pmid = rng.choice(list(output[index]))
                output[-1][selected_pmid] = output[index].pop(selected_pmid)

        return output

    # split_dataset.py: CV_set, testset = split(dataset, 2)
    initial_splits = official_split(dataset, 2)
    cv_pool = initial_splits[0]
    test_partition = initial_splits[1]

    # split_dataset.py: CV_sets = split(CV_set, 10)
    cv_folds = official_split(cv_pool, n_folds)
    dev_partition = cv_folds[fold]

    # split_dataset.py: combine_other(CV_sets, fold)
    train_partition: dict[str, dict[str, Any]] = {}
    for index, fold_records in enumerate(cv_folds):
        if index != fold:
            train_partition.update(fold_records)

    expected_total = len(dataset)
    if (
        len(train_partition) + len(dev_partition) + len(test_partition)
        != expected_total
    ):
        raise DataPreparationError("Official PubMedQA partitions do not cover PQA-L.")

    partition_ids = [
        set(train_partition),
        set(dev_partition),
        set(test_partition),
    ]
    if (
        partition_ids[0] & partition_ids[1]
        or partition_ids[0] & partition_ids[2]
        or partition_ids[1] & partition_ids[2]
    ):
        raise DataPreparationError("Official PubMedQA partitions overlap.")

    return {
        "train": list(train_partition.values()),
        "dev": list(dev_partition.values()),
        "test": list(test_partition.values()),
    }


def deduplicate_medqa_training_records(
    records: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Remove duplicate MedQA question stems without choosing among conflicts.

    Exact repeated variants are collapsed to their first occurrence. If the
    same normalized question has different answer options or targets, every
    variant in that group is excluded because the source provides no safe,
    deterministic basis for selecting one.
    """
    grouped: dict[str, list[tuple[int, Mapping[str, Any]]]] = defaultdict(list)

    for index, record in enumerate(records):
        question_hash = normalized_question_hash(record["question"])
        grouped[question_hash].append((index, record))

    retained_indices: set[int] = set()
    identical_groups_collapsed = 0
    identical_rows_removed = 0
    conflicting_groups = []

    for question_hash, group in grouped.items():
        if len(group) == 1:
            retained_indices.add(group[0][0])
            continue

        signatures = {
            json.dumps(
                {
                    "options": record.get("options"),
                    "answer_label": record.get("answer_label"),
                    "answer_text": record.get("answer_text"),
                },
                sort_keys=True,
                ensure_ascii=False,
                separators=(",", ":"),
            )
            for _, record in group
        }

        if len(signatures) == 1:
            retained_indices.add(group[0][0])
            identical_groups_collapsed += 1
            identical_rows_removed += len(group) - 1
            continue

        conflicting_groups.append(
            {
                "question_hash": question_hash,
                "source_indices": [index for index, _ in group],
                "example_ids": [
                    str(record.get("example_id"))
                    for _, record in group
                ],
                "answer_labels": sorted(
                    {str(record.get("answer_label")) for _, record in group}
                ),
                "option_variants": len(
                    {
                        json.dumps(
                            record.get("options"),
                            sort_keys=True,
                            ensure_ascii=False,
                        )
                        for _, record in group
                    }
                ),
            }
        )

    retained = [
        dict(record)
        for index, record in enumerate(records)
        if index in retained_indices
    ]
    conflicting_rows_removed = sum(
        len(group["source_indices"]) for group in conflicting_groups
    )

    audit = {
        "policy": (
            "Collapse exact duplicate question/option/target rows to the first "
            "occurrence; exclude every row in a question group with conflicting "
            "options or targets."
        ),
        "input_records": len(records),
        "retained_records": len(retained),
        "duplicate_question_groups": sum(
            len(group) > 1 for group in grouped.values()
        ),
        "identical_duplicate_groups_collapsed": identical_groups_collapsed,
        "identical_duplicate_rows_removed": identical_rows_removed,
        "conflicting_question_groups_excluded": len(conflicting_groups),
        "conflicting_records_excluded": conflicting_rows_removed,
        "conflicting_groups": conflicting_groups,
    }
    return retained, audit


def stratified_sample(
    records: Sequence[Mapping[str, Any]],
    sample_size: int,
    label_field: str,
    seed: int = 42,
    id_field: str = "example_id",
) -> list[dict[str, Any]]:
    """Select a deterministic, label-stratified sample."""
    if not records:
        raise DataPreparationError("Cannot sample from an empty dataset.")
    if isinstance(sample_size, bool) or not isinstance(sample_size, int):
        raise DataPreparationError("sample_size must be an integer.")
    if not 0 < sample_size <= len(records):
        raise DataPreparationError(
            "sample_size must be between 1 and the dataset size."
        )
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise DataPreparationError("seed must be non-negative.")

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_ids = set()

    for record in records:
        if label_field not in record:
            raise DataPreparationError(f"Missing label field: {label_field}")
        example_id = record.get(id_field)
        if not isinstance(example_id, str) or not example_id.strip():
            raise DataPreparationError(f"Invalid or missing example ID: {id_field}")
        if example_id in seen_ids:
            raise DataPreparationError(f"Duplicate example ID: {example_id}")
        seen_ids.add(example_id)
        groups[str(record[label_field])].append(dict(record))

    total = len(records)
    allocations: dict[str, int] = {}
    remainders: dict[str, float] = {}
    for label, group in groups.items():
        exact_quota = sample_size * len(group) / total
        allocations[label] = int(exact_quota)
        remainders[label] = exact_quota - allocations[label]

    remaining = sample_size - sum(allocations.values())
    ordered_labels = sorted(
        groups,
        key=lambda label: (-remainders[label], label),
    )
    for label in ordered_labels[:remaining]:
        allocations[label] += 1

    rng = random.Random(seed)
    selected = []
    for label in sorted(groups):
        group = sorted(groups[label], key=lambda record: record[id_field])
        count = allocations[label]
        if count:
            selected.extend(rng.sample(group, count))

    return sorted(selected, key=lambda record: record[id_field])


def interleave_sft_records(
    medqa_records: Sequence[Mapping[str, Any]],
    pubmedqa_records: Sequence[Mapping[str, Any]],
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministically interleave two datasets in proportion to size."""
    if not medqa_records or not pubmedqa_records:
        raise DataPreparationError(
            "Both MedQA and PubMedQA datasets must be non-empty."
        )

    medqa = [dict(record) for record in medqa_records]
    pubmedqa = [dict(record) for record in pubmedqa_records]

    rng = random.Random(seed)
    rng.shuffle(medqa)
    rng.shuffle(pubmedqa)

    result = []
    med_idx = 0
    pub_idx = 0
    while med_idx < len(medqa) or pub_idx < len(pubmedqa):
        med_progress = (
            med_idx / len(medqa) if med_idx < len(medqa) else float("inf")
        )
        pub_progress = (
            pub_idx / len(pubmedqa) if pub_idx < len(pubmedqa) else float("inf")
        )
        if med_progress <= pub_progress:
            result.append(medqa[med_idx])
            med_idx += 1
        else:
            result.append(pubmedqa[pub_idx])
            pub_idx += 1

    return result


def label_distribution(
    records: Sequence[Mapping[str, Any]],
    label_field: str,
) -> dict[str, int]:
    """Calculate the distribution of labels in a dataset."""
    distribution: dict[str, int] = {}
    for record in records:
        if label_field not in record:
            raise DataPreparationError(f"Missing label field: {label_field}")
        label = str(record[label_field])
        distribution[label] = distribution.get(label, 0) + 1
    return dict(sorted(distribution.items()))


def write_jsonl(
    records: Sequence[Mapping[str, Any]],
    output_path: str | Path,
) -> Path:
    """Write records to JSONL using an atomic file replacement."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(path.name + ".tmp")

    try:
        with temp_path.open("w", encoding="utf-8") as file:
            for record in records:
                file.write(
                    json.dumps(
                        dict(record),
                        ensure_ascii=False,
                        sort_keys=True,
                    )
                    + "\n"
                )
            file.flush()
            os.fsync(file.fileno())
        os.replace(temp_path, path)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise

    return path


def read_jsonl(input_path: str | Path) -> list[dict[str, Any]]:
    """Read and validate JSONL records."""
    path = Path(input_path)
    if not path.is_file():
        raise FileNotFoundError(f"JSONL file not found: {path}")

    records = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DataPreparationError(
                    f"Invalid JSON at line {line_number}: {exc}"
                ) from exc
            if not isinstance(record, dict):
                raise DataPreparationError(
                    f"Expected JSON object at line {line_number}."
                )
            records.append(record)

    return records


def _to_medqa_record(
    record: Mapping[str, Any],
    include_target: bool,
) -> dict[str, Any]:
    """Convert one normalized MedQA row to the shared task schema."""
    label = record["answer_label"]
    output = {
        "example_id": record["example_id"],
        "source": "medqa",
        "task_name": MEDQA_TASK_NAME,
        "label": label,
        "gold_label": label,
        "messages": build_medqa_messages(
            question=record["question"],
            options=record["options"],
        ),
    }
    if include_target:
        output["target"] = format_medqa_target(label)
    return output


def _to_pubmedqa_record(
    record: Mapping[str, Any],
    include_target: bool,
) -> dict[str, Any]:
    """Convert one normalized PubMedQA row to the shared task schema."""
    label = record["final_decision"]
    output = {
        "example_id": record["example_id"],
        "source": "pubmedqa_pqa_l",
        "task_name": PUBMEDQA_TASK_NAME,
        "label": label,
        "gold_label": label,
        "messages": build_pubmedqa_messages(
            question=record["question"],
            context=record["context"],
        ),
    }
    if include_target:
        output["target"] = format_pubmedqa_target(label)
    return output


def _write_json(path: Path, data: Mapping[str, Any]) -> None:
    """Write a JSON object atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with temp_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False, default=str)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())
    os.replace(temp_path, path)


def _fingerprint_records(records: Sequence[Mapping[str, Any]]) -> str:
    """Compute a stable SHA256 fingerprint over ordered JSON records."""
    serialized = json.dumps(
        list(records),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _write_quality_report(
    path: Path,
    counts: Mapping[str, int],
    medqa_distributions: Mapping[str, Mapping[str, int]],
    pubmedqa_distributions: Mapping[str, Mapping[str, int]],
    leakage_checks: Mapping[str, bool],
    source_revisions: Mapping[str, Any],
    medqa_duplicate_resolution: Mapping[str, Any],
) -> None:
    """Write a compact data provenance and quality report."""
    lines = [
        "# Data preparation and quality report",
        "",
        "This report describes the deterministic research dataset samples.",
        "It is not a clinical validation report.",
        "",
        "## Source revisions",
        "",
        f"- MedQA dataset: `{source_revisions.get('medqa_dataset_id')}`",
        f"- MedQA requested revision: `{source_revisions.get('medqa_revision')}`",
        f"- PubMedQA repository: `{source_revisions.get('pubmedqa_repository')}`",
        f"- PubMedQA Git commit: `{source_revisions.get('pubmedqa_git_sha')}`",
        "",
        "## Generated record counts",
        "",
        "| File/partition | Records |",
        "|---|---:|",
    ]
    for name, count in counts.items():
        lines.append(f"| {name} | {count} |")

    lines.extend(
        [
            "",
            "## MedQA training duplicate-question handling",
            "",
            f"- Policy: {medqa_duplicate_resolution.get('policy')}",
            (
                "- Input/retained training rows: "
                f"{medqa_duplicate_resolution.get('input_records')} / "
                f"{medqa_duplicate_resolution.get('retained_records')}"
            ),
            (
                "- Exact duplicate rows collapsed: "
                f"{medqa_duplicate_resolution.get('identical_duplicate_rows_removed')}"
            ),
            (
                "- Conflicting question groups excluded: "
                f"{medqa_duplicate_resolution.get('conflicting_question_groups_excluded')}"
            ),
            (
                "- Conflicting records excluded: "
                f"{medqa_duplicate_resolution.get('conflicting_records_excluded')}"
            ),
        ]
    )
    for group in medqa_duplicate_resolution.get("conflicting_groups", []):
        lines.append(
            "- Excluded conflicting group: "
            f"question_hash={group['question_hash']}, "
            f"source_indices={group['source_indices']}, "
            f"example_ids={group['example_ids']}"
        )

    lines.extend(["", "## MedQA label distributions", ""])
    for name, distribution in medqa_distributions.items():
        lines.append(f"- **{name}:** {json.dumps(distribution, sort_keys=True)}")

    lines.extend(["", "## PubMedQA label distributions", ""])
    for name, distribution in pubmedqa_distributions.items():
        lines.append(f"- **{name}:** {json.dumps(distribution, sort_keys=True)}")

    lines.extend(["", "## Leakage checks", ""])
    for name, passed in leakage_checks.items():
        lines.append(f"- {name}: {'PASS' if passed else 'FAIL'}")

    lines.extend(
        [
            "",
            (
                "Invalid or unexpected source schemas stop preparation rather "
                "than being silently repaired."
            ),
            (
                "PubMedQA prompts contain the question and abstract/context only; "
                "labels and long answers are targets or metadata, not prompt content."
            ),
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text("\n".join(lines), encoding="utf-8")
    os.replace(temp_path, path)


def prepare_datasets(
    config: dict[str, Any],
    output_dir: str | Path,
) -> dict[str, Any]:
    """Download sources, reproduce official splits, sample, and write data.

    Outputs include canonical SFT records, validation/test manifests,
    synthetic PubMedQA preference pairs, sample manifests, and a data
    quality report. Every sample is deterministic under the configured
    seed and all benchmark prompts are generated by the shared templates.
    """
    if not isinstance(config, Mapping):
        raise DataPreparationError("Preparation config must be a mapping.")

    medqa_config = config.get("medqa")
    pubmedqa_config = config.get("pubmedqa")
    if not isinstance(medqa_config, Mapping) or not isinstance(pubmedqa_config, Mapping):
        raise DataPreparationError("medqa and pubmedqa config sections are required.")

    seed = config.get("seed", 42)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise DataPreparationError("seed must be a non-negative integer.")

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir = output_dir / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------
    # MedQA: load the English question configuration and verify splits.
    # ---------------------------------------------------------------
    medqa_dataset_id = str(medqa_config.get("dataset_id", "awinml/medqa"))
    medqa_config_name = str(medqa_config.get("config", "questions"))
    medqa_revision = medqa_config.get("revision")
    medqa_dataset = load_huggingface_dataset(
        dataset_id=medqa_dataset_id,
        config_name=medqa_config_name,
        revision=medqa_revision,
        cache_dir=medqa_config.get("cache_dir"),
    )

    required_splits = ("train", "validation", "test")
    missing_splits = [
        split_name
        for split_name in required_splits
        if split_name not in medqa_dataset
    ]
    if missing_splits:
        raise DataPreparationError(
            f"MedQA source is missing required official splits: {missing_splits}"
        )

    medqa_expected_counts = {
        "train": medqa_config.get("expected_train_records", 10178),
        "validation": medqa_config.get("expected_validation_records", 1272),
        "test": medqa_config.get("expected_test_records", 1273),
    }
    medqa_normalized: dict[str, list[dict[str, Any]]] = {}
    medqa_fingerprints: dict[str, str | None] = {}
    medqa_source_split_counts: dict[str, int] = {}

    for split_name in required_splits:
        source_split = medqa_dataset[split_name]
        medqa_source_split_counts[split_name] = len(source_split)
        expected_count = medqa_expected_counts[split_name]
        if expected_count is not None and len(source_split) != int(expected_count):
            raise DataPreparationError(
                f"MedQA {split_name} count changed: expected {expected_count}, "
                f"received {len(source_split)}."
            )

        normalized = [
            normalize_medqa_row(row, split=split_name)
            for row in source_split
        ]
        medqa_normalized[split_name] = normalized
        medqa_fingerprints[split_name] = getattr(
            source_split,
            "_fingerprint",
            None,
        )

    medqa_normalized["train"], medqa_duplicate_resolution = (
        deduplicate_medqa_training_records(medqa_normalized["train"])
    )
    if not medqa_normalized["train"]:
        raise DataPreparationError(
            "No MedQA training records remain after duplicate-question resolution."
        )

    validate_medqa_splits(
        medqa_normalized["train"],
        medqa_normalized["validation"],
        medqa_normalized["test"],
    )

    medqa_train_sample = stratified_sample(
        medqa_normalized["train"],
        sample_size=int(medqa_config.get("train_samples", 2000)),
        label_field="answer_label",
        seed=seed,
    )
    medqa_validation_sample = stratified_sample(
        medqa_normalized["validation"],
        sample_size=int(medqa_config.get("validation_samples", 300)),
        label_field="answer_label",
        seed=seed,
    )
    medqa_test_sample = stratified_sample(
        medqa_normalized["test"],
        sample_size=int(medqa_config.get("test_samples", 500)),
        label_field="answer_label",
        seed=seed,
    )

    medqa_train_sft = [
        _to_medqa_record(record, include_target=True)
        for record in medqa_train_sample
    ]
    medqa_validation = [
        _to_medqa_record(record, include_target=False)
        for record in medqa_validation_sample
    ]
    medqa_validation_sft = [
        _to_medqa_record(record, include_target=True)
        for record in medqa_validation_sample
    ]
    medqa_test = [
        _to_medqa_record(record, include_target=False)
        for record in medqa_test_sample
    ]

    # ---------------------------------------------------------------
    # PubMedQA: clone the official repository and load PQA-L source JSON.
    # ---------------------------------------------------------------
    pubmedqa_source = str(
        pubmedqa_config.get(
            "source_repo",
            "https://github.com/pubmedqa/pubmedqa",
        )
    )
    source_root = output_dir.parent / "raw" / "pubmedqa_official"
    clone_metadata = clone_git_repository(
        repo_url=pubmedqa_source,
        destination=source_root,
        revision=pubmedqa_config.get("source_revision"),
    )
    pubmedqa_git_sha = clone_metadata["commit_sha"]

    pqa_l_path = source_root / str(
        pubmedqa_config.get("source_file", "data/ori_pqal.json")
    )
    if not pqa_l_path.is_file():
        raise FileNotFoundError(
            f"Official PubMedQA PQA-L source file not found: {pqa_l_path}"
        )
    with pqa_l_path.open("r", encoding="utf-8") as file:
        raw_pqa_l = json.load(file)
    if not isinstance(raw_pqa_l, dict):
        raise DataPreparationError("Official ori_pqal.json must contain a JSON object.")

    expected_pubmedqa_records = pubmedqa_config.get("expected_records", 1000)
    if (
        expected_pubmedqa_records is not None
        and len(raw_pqa_l) != int(expected_pubmedqa_records)
    ):
        raise DataPreparationError(
            f"Official PQA-L count changed: expected {expected_pubmedqa_records}, "
            f"received {len(raw_pqa_l)}."
        )

    official_fold = int(pubmedqa_config.get("official_fold", 0))
    official_seed = int(pubmedqa_config.get("official_seed", 0))
    n_folds = int(pubmedqa_config.get("n_folds", 10))

    pubmedqa_official = create_official_pubmedqa_splits(
        records=raw_pqa_l,
        fold=official_fold,
        seed=official_seed,
        n_folds=n_folds,
    )

    # The training fold is split into disjoint SFT and DPO subsets.
    pubmedqa_sft_sample = stratified_sample(
        pubmedqa_official["train"],
        sample_size=int(pubmedqa_config.get("sft_samples", 200)),
        label_field="final_decision",
        seed=seed,
    )
    sft_ids = {record["example_id"] for record in pubmedqa_sft_sample}
    pubmedqa_dpo_pool = [
        record
        for record in pubmedqa_official["train"]
        if record["example_id"] not in sft_ids
    ]
    dpo_count = int(pubmedqa_config.get("dpo_pairs", 250))
    if len(pubmedqa_dpo_pool) != dpo_count:
        raise DataPreparationError(
            "The official PubMedQA fold training pool does not leave exactly "
            f"{dpo_count} disjoint DPO records after SFT sampling; "
            f"available={len(pubmedqa_dpo_pool)}."
        )

    pubmedqa_dpo_pairs = build_dpo_pairs(
        records=pubmedqa_dpo_pool,
        seed=seed,
        expected_pairs=dpo_count,
        sft_records=pubmedqa_sft_sample,
        dev_records=pubmedqa_official["dev"],
        test_records=pubmedqa_official["test"],
    )

    validate_pubmedqa_splits(
        sft=pubmedqa_sft_sample,
        dpo=pubmedqa_dpo_pool,
        dev=pubmedqa_official["dev"],
        test=pubmedqa_official["test"],
    )

    pubmedqa_sft = [
        _to_pubmedqa_record(record, include_target=True)
        for record in pubmedqa_sft_sample
    ]
    pubmedqa_validation = [
        _to_pubmedqa_record(record, include_target=False)
        for record in pubmedqa_official["dev"]
    ]
    pubmedqa_validation_sft = [
        _to_pubmedqa_record(record, include_target=True)
        for record in pubmedqa_official["dev"]
    ]
    pubmedqa_test = [
        _to_pubmedqa_record(record, include_target=False)
        for record in pubmedqa_official["test"]
    ]

    # ---------------------------------------------------------------
    # Cross-partition isolation and shared multi-task SFT manifests.
    # ---------------------------------------------------------------
    medqa_test_ids = {
        record["example_id"]
        for record in medqa_test
    }
    medqa_training_pools = {
        "medqa_sft": medqa_train_sft,
        "medqa_validation": medqa_validation,
    }
    if any(
        medqa_test_ids.intersection(
            str(record["example_id"])
            for record in pool
        )
        for pool in medqa_training_pools.values()
    ):
        raise DataPreparationError("MedQA test examples overlap with train/validation.")

    pubmedqa_test_isolated = validate_test_isolation(
        test_records=pubmedqa_official["test"],
        training_pools={
            "sft": pubmedqa_sft_sample,
            "dpo": pubmedqa_dpo_pool,
            "dev": pubmedqa_official["dev"],
        },
    )

    sft_train = interleave_sft_records(
        medqa_train_sft,
        pubmedqa_sft,
        seed=seed,
    )
    sft_validation = interleave_sft_records(
        medqa_validation_sft,
        pubmedqa_validation_sft,
        seed=seed,
    )

    # The ablation is a deterministic subset of the 2,000-example
    # MedQA training sample. Keep the PubMedQA SFT rows unchanged.
    ablation_count = int(
        medqa_config.get(
            "ablation_train_samples",
            min(1000, len(medqa_train_sample)),
        )
    )
    if not 1 <= ablation_count <= len(medqa_train_sample):
        raise DataPreparationError(
            "medqa.ablation_train_samples must be between 1 and "
            f"{len(medqa_train_sample)}."
        )
    medqa_ablation_sample = stratified_sample(
        medqa_train_sample,
        sample_size=ablation_count,
        label_field="answer_label",
        seed=seed,
    )
    medqa_ablation_sft = [
        _to_medqa_record(record, include_target=True)
        for record in medqa_ablation_sample
    ]
    sft_train_ablation = interleave_sft_records(
        medqa_ablation_sft,
        pubmedqa_sft,
        seed=seed,
    )

    # Persist all task-specific and combined data files.
    output_records = {
        "medqa_train.jsonl": medqa_train_sft,
        "medqa_train_ablation.jsonl": medqa_ablation_sft,
        "medqa_validation.jsonl": medqa_validation,
        "medqa_validation_sft.jsonl": medqa_validation_sft,
        "medqa_test.jsonl": medqa_test,
        "pubmedqa_sft.jsonl": pubmedqa_sft,
        "pubmedqa_validation.jsonl": pubmedqa_validation,
        "pubmedqa_validation_sft.jsonl": pubmedqa_validation_sft,
        "pubmedqa_test.jsonl": pubmedqa_test,
        "pubmedqa_dpo_pairs.jsonl": pubmedqa_dpo_pairs,
        "sft_train.jsonl": sft_train,
        "sft_train_ablation.jsonl": sft_train_ablation,
        "sft_validation.jsonl": sft_validation,
    }
    for filename, records_to_write in output_records.items():
        write_jsonl(records_to_write, output_dir / filename)

    counts = {
        name.removesuffix(".jsonl"): len(records_to_write)
        for name, records_to_write in output_records.items()
    }

    medqa_distributions = {
        "train_sample": label_distribution(
            medqa_train_sample,
            "answer_label",
        ),
        "ablation_train_sample": label_distribution(
            medqa_ablation_sample,
            "answer_label",
        ),
        "validation_sample": label_distribution(
            medqa_validation_sample,
            "answer_label",
        ),
        "test_sample": label_distribution(
            medqa_test_sample,
            "answer_label",
        ),
    }
    pubmedqa_distributions = {
        "official_train": label_distribution(
            pubmedqa_official["train"],
            "final_decision",
        ),
        "sft_sample": label_distribution(
            pubmedqa_sft_sample,
            "final_decision",
        ),
        "dpo_sample": label_distribution(
            pubmedqa_dpo_pool,
            "final_decision",
        ),
        "dev": label_distribution(
            pubmedqa_official["dev"],
            "final_decision",
        ),
        "test": label_distribution(
            pubmedqa_official["test"],
            "final_decision",
        ),
    }

    medqa_source_revisions = {
        name: medqa_fingerprints[name]
        for name in required_splits
    }
    source_revisions = {
        "medqa_dataset_id": medqa_dataset_id,
        "medqa_config": medqa_config_name,
        "medqa_revision": medqa_revision,
        "medqa_split_fingerprints": medqa_source_revisions,
        "pubmedqa_repository": pubmedqa_source,
        "pubmedqa_git_sha": pubmedqa_git_sha,
        "pubmedqa_source_file": str(pqa_l_path.relative_to(source_root)),
    }

    leakage_checks = {
        "medqa_official_splits_question_disjoint": True,
        "medqa_test_isolated_from_train_and_validation": True,
        "pubmedqa_sft_dpo_dev_test_ids_pmids_and_questions_disjoint": True,
        "pubmedqa_test_isolated_from_all_training_and_dev_partitions": pubmedqa_test_isolated,
    }

    sampling_metadata = {
        "seed": seed,
        "medqa": {
            "train_samples": len(medqa_train_sample),
            "ablation_train_samples": len(medqa_ablation_sample),
            "validation_samples": len(medqa_validation_sample),
            "test_samples": len(medqa_test_sample),
            "stratify_by": "answer_label",
            "duplicate_resolution": medqa_duplicate_resolution,
        },
        "pubmedqa": {
            "official_fold": official_fold,
            "official_seed": official_seed,
            "official_n_folds": n_folds,
            "sft_samples": len(pubmedqa_sft_sample),
            "dpo_pairs": len(pubmedqa_dpo_pairs),
            "dev_samples": len(pubmedqa_official["dev"]),
            "test_samples": len(pubmedqa_official["test"]),
            "preference_origin": "synthetic_from_expert_gold_label",
        },
    }

    manifest = {
        "seed": seed,
        "source_revisions": source_revisions,
        "counts": counts,
        "sampling_metadata": sampling_metadata,
        "medqa": {
            "source_split_counts": medqa_source_split_counts,
            "post_deduplication_split_counts": {
                name: len(medqa_normalized[name])
                for name in required_splits
            },
            "training_duplicate_resolution": medqa_duplicate_resolution,
            "sample_ids": {
                "train": [row["example_id"] for row in medqa_train_sample],
                "ablation_train": [
                    row["example_id"] for row in medqa_ablation_sample
                ],
                "validation": [
                    row["example_id"] for row in medqa_validation_sample
                ],
                "test": [row["example_id"] for row in medqa_test_sample],
            },
            "label_distributions": medqa_distributions,
        },
        "pubmedqa": {
            "official_split_ids": {
                name: [row["example_id"] for row in records]
                for name, records in pubmedqa_official.items()
            },
            "sft_ids": [row["example_id"] for row in pubmedqa_sft_sample],
            "dpo_ids": [row["example_id"] for row in pubmedqa_dpo_pool],
            "label_distributions": pubmedqa_distributions,
        },
        "leakage_checks": leakage_checks,
    }
    _write_json(manifest_dir / "dataset_manifest.json", manifest)

    fingerprints = {
        name: _fingerprint_records(records_to_write)
        for name, records_to_write in output_records.items()
    }
    _write_json(
        manifest_dir / "dataset_fingerprints.json",
        fingerprints,
    )

    report_path = output_dir.parent.parent / "reports" / "data_quality_report.md"
    _write_quality_report(
        path=report_path,
        counts=counts,
        medqa_distributions=medqa_distributions,
        pubmedqa_distributions=pubmedqa_distributions,
        leakage_checks=leakage_checks,
        source_revisions=source_revisions,
        medqa_duplicate_resolution=medqa_duplicate_resolution,
    )

    return {
        "counts": counts,
        "fingerprints": fingerprints,
        "source_revisions": source_revisions,
        "leakage_checks": leakage_checks,
        "leakage_checks_passed": all(leakage_checks.values()),
        "sampling_metadata": sampling_metadata,
        "artifact_paths": [
            str(manifest_dir),
            str(report_path),
            str(manifest_dir / "dataset_fingerprints.json"),
        ],
    }


