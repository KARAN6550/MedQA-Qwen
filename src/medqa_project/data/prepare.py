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

    lines.extend(["", "## MedQA label distributions", ""])
    for name, distribution in medqa_distributions.items():
        lines.append(f"- **{name}:** {json.dumps(distribution, sort_keys=True)}")

    lines.extend(["", "## PubMedQA label distributions", ""])
    for name, distribution in pubmedqa_distributions.items():
        lines.append(f"- **{name}:** {json.dumps(distribution, sort_keys=True)}")

    lines.extend(["", "## Leakage checks", ""])
    for name, passed in leakage_checks.items():
        lines.append(f"- {name}: {'PASS' if passed else 'FAIL'}")

    lines.extend([
        "",
        "Invalid or unexpected source schemas stop preparation rather than being silently repaired.",
        "PubMedQA prompts contain the question and abstract/context only; labels and long answers are targets or metadata, not prompt content.",
        "",
    ])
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

    for split_name in required_splits:
        source_split = medqa_dataset[split_name]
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

    # Persist all task-specific and combined data files.
    output_records = {
        "medqa_train.jsonl": medqa_train_sft,
        "medqa_validation.jsonl": medqa_validation,
        "medqa_validation_sft.jsonl": medqa_validation_sft,
        "medqa_test.jsonl": medqa_test,
        "pubmedqa_sft.jsonl": pubmedqa_sft,
        "pubmedqa_validation.jsonl": pubmedqa_validation,
        "pubmedqa_validation_sft.jsonl": pubmedqa_validation_sft,
        "pubmedqa_test.jsonl": pubmedqa_test,
        "pubmedqa_dpo_pairs.jsonl": pubmedqa_dpo_pairs,
        "sft_train.jsonl": sft_train,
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
            "validation_samples": len(medqa_validation_sample),
            "test_samples": len(medqa_test_sample),
            "stratify_by": "answer_label",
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
            "source_split_counts": {
                name: len(medqa_normalized[name])
                for name in required_splits
            },
            "sample_ids": {
                "train": [row["example_id"] for row in medqa_train_sample],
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



def _canonical_record(
    source_row: Mapping[str, Any],
    task_name: str,
    split: str,
) -> dict[str, Any]:
    """Convert one normalized source row into the shared training schema."""
    from .prompts import (
        build_medqa_messages,
        build_pubmedqa_messages,
        format_medqa_target,
        format_pubmedqa_target,
    )

    if task_name == "medqa_mcq":
        messages = build_medqa_messages(
            question=str(source_row["question"]),
            options=source_row["options"],
        )
        label = str(source_row["answer_label"])
        target = format_medqa_target(label)
    elif task_name == "pubmedqa_evidence":
        messages = build_pubmedqa_messages(
            question=str(source_row["question"]),
            context=str(source_row["context"]),
        )
        label = str(source_row["final_decision"])
        target = format_pubmedqa_target(label)
    else:
        raise DataPreparationError(f"Unsupported task: {task_name}")

    return {
        "example_id": str(source_row["example_id"]),
        "source": str(source_row["source"]),
        "task_name": task_name,
        "messages": messages,
        "target": target,
        "label": label,
        "split": split,
        "question": source_row["question"],
        "pmid": source_row.get("pmid"),
    }


def _write_manifest(
    path: Path,
    records: Sequence[Mapping[str, Any]],
    label_field: str = "label",
) -> dict[str, Any]:
    """Write deterministic IDs and label counts for one dataset partition."""
    import hashlib

    ids = [str(record["example_id"]) for record in records]
    payload = "\n".join(ids).encode("utf-8")
    manifest = {
        "count": len(records),
        "example_ids": ids,
        "id_list_sha256": hashlib.sha256(payload).hexdigest(),
        "label_distribution": label_distribution(records, label_field),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def prepare_datasets(
    config: Mapping[str, Any],
    output_dir: str | Path,
) -> dict[str, Any]:
    """
    Download the configured official sources and create every fixed split.

    MedQA uses its published train/validation/test boundaries. PubMedQA
    uses the official PQA-L preprocessing split procedure, then disjoint
    fold-0 SFT and DPO subsets. All outputs use the shared prompt schema.
    """
    import hashlib
    import json
    from pathlib import Path

    from .download import clone_git_repository, load_huggingface_dataset
    from .dpo_pairs import build_dpo_pairs
    from .leakage import (
        validate_medqa_splits,
        validate_pubmedqa_splits,
        validate_test_isolation,
    )
    from .medqa import normalize_medqa_row
    from .pubmedqa import (
        create_official_pubmedqa_splits,
        normalize_pubmedqa_row,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = output_dir.parent / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    seed = int(config.get("seed", 42))
    medqa_config = dict(config["medqa"])
    pubmedqa_config = dict(config["pubmedqa"])

    # 1. Load MedQA's official train/validation/test splits.
    medqa_dataset = load_huggingface_dataset(
        dataset_id=medqa_config.get("dataset_id", "awinml/medqa"),
        config_name=medqa_config.get("config", "questions"),
        revision=medqa_config.get("revision"),
        cache_dir=raw_dir / "hf_cache",
    )

    medqa_source: dict[str, list[dict[str, Any]]] = {}
    expected_counts = {
        "train": medqa_config.get("expected_train_records"),
        "validation": medqa_config.get("expected_validation_records"),
        "test": medqa_config.get("expected_test_records"),
    }

    for split in ("train", "validation", "test"):
        if split not in medqa_dataset:
            raise DataPreparationError(
                f"MedQA source is missing official split {split!r}."
            )
        source_rows = [dict(row) for row in medqa_dataset[split]]
        expected = expected_counts[split]
        if expected is not None and len(source_rows) != int(expected):
            raise DataPreparationError(
                f"MedQA {split} split has {len(source_rows)} rows; "
                f"expected {expected}."
            )
        medqa_source[split] = [
            normalize_medqa_row(row, split=split)
            for row in source_rows
        ]

    medqa_train = stratified_sample(
        medqa_source["train"],
        sample_size=int(medqa_config["train_samples"]),
        label_field=medqa_config.get("stratify_by", "answer_label"),
        seed=seed,
    )
    medqa_validation = stratified_sample(
        medqa_source["validation"],
        sample_size=int(medqa_config["validation_samples"]),
        label_field=medqa_config.get("stratify_by", "answer_label"),
        seed=seed,
    )
    medqa_test = stratified_sample(
        medqa_source["test"],
        sample_size=int(medqa_config["test_samples"]),
        label_field=medqa_config.get("stratify_by", "answer_label"),
        seed=seed,
    )

    validate_medqa_splits(
        medqa_train,
        medqa_validation,
        medqa_test,
    )

    medqa_train_records = [
        _canonical_record(row, "medqa_mcq", "train")
        for row in medqa_train
    ]
    medqa_validation_records = [
        _canonical_record(row, "medqa_mcq", "validation")
        for row in medqa_validation
    ]
    medqa_test_records = [
        _canonical_record(row, "medqa_mcq", "test")
        for row in medqa_test
    ]

    # 2. Clone and load the official PQA-L source JSON.
    repo_path = raw_dir / "pubmedqa"
    git_info = clone_git_repository(
        repo_url=pubmedqa_config.get(
            "source_repo", "https://github.com/pubmedqa/pubmedqa"
        ),
        destination=repo_path,
        revision=pubmedqa_config.get("source_revision"),
    )
    source_file = repo_path / pubmedqa_config.get(
        "source_file", "data/ori_pqal.json"
    )
    if not source_file.is_file():
        raise FileNotFoundError(
            f"Official PubMedQA PQA-L file not found: {source_file}"
        )
    with source_file.open("r", encoding="utf-8") as file:
        raw_pqal = json.load(file)
    if not isinstance(raw_pqal, dict):
        raise DataPreparationError(
            "Official PQA-L source must be a PMID-keyed JSON object."
        )

    expected_pqal = pubmedqa_config.get("expected_records", 1000)
    if expected_pqal is not None and len(raw_pqal) != int(expected_pqal):
        raise DataPreparationError(
            f"PQA-L contains {len(raw_pqal)} rows; expected {expected_pqal}."
        )

    official_splits = create_official_pubmedqa_splits(
        dataset=raw_pqal,
        fold=int(pubmedqa_config.get("official_fold", 0)),
        seed=int(pubmedqa_config.get("official_seed", 0)),
    )
    if len(official_splits["test"]) != 500:
        raise DataPreparationError(
            "Official PubMedQA held-out test split must contain 500 examples."
        )
    if len(official_splits["dev"]) != 50:
        raise DataPreparationError(
            "Official PubMedQA fold-0 dev split must contain 50 examples."
        )
    expected_fold_train = 450
    if len(official_splits["train"]) != expected_fold_train:
        raise DataPreparationError(
            "Official PubMedQA fold-0 train split must contain "
            f"{expected_fold_train} examples."
        )

    # 3. Disjoint stratified SFT and DPO subsets from fold-0 train.
    pubmedqa_sft_source = stratified_sample(
        official_splits["train"],
        sample_size=int(pubmedqa_config.get("sft_samples", 200)),
        label_field="final_decision",
        seed=seed,
    )
    sft_ids = {row["example_id"] for row in pubmedqa_sft_source}
    pubmedqa_dpo_source = [
        row for row in official_splits["train"]
        if row["example_id"] not in sft_ids
    ]
    expected_dpo = int(pubmedqa_config.get("dpo_pairs", 250))
    if len(pubmedqa_dpo_source) != expected_dpo:
        raise DataPreparationError(
            f"Disjoint PubMedQA DPO pool has {len(pubmedqa_dpo_source)} "
            f"examples; expected {expected_dpo}."
        )

    pubmedqa_dev_source = official_splits["dev"]
    pubmedqa_test_source = official_splits["test"]
    validate_pubmedqa_splits(
        pubmedqa_sft_source,
        pubmedqa_dpo_source,
        pubmedqa_dev_source,
        pubmedqa_test_source,
    )

    pubmedqa_sft_records = [
        _canonical_record(row, "pubmedqa_evidence", "train")
        for row in pubmedqa_sft_source
    ]
    pubmedqa_validation_records = [
        _canonical_record(row, "pubmedqa_evidence", "validation")
        for row in pubmedqa_dev_source
    ]
    pubmedqa_test_records = [
        _canonical_record(row, "pubmedqa_evidence", "test")
        for row in pubmedqa_test_source
    ]

    dpo_pairs = build_dpo_pairs(
        records=pubmedqa_dpo_source,
        seed=seed,
        expected_pairs=expected_dpo,
        sft_records=pubmedqa_sft_source,
        dev_records=pubmedqa_dev_source,
        test_records=pubmedqa_test_source,
    )

    # 4. Assemble fixed SFT sets. The progressive interleave maintains a
    # near 90:10 MedQA:PubMedQA ratio without repeating PubMedQA rows.
    sft_train_records = interleave_sft_records(
        medqa_train_records,
        pubmedqa_sft_records,
        seed=seed,
    )
    sft_validation_records = interleave_sft_records(
        medqa_validation_records,
        pubmedqa_validation_records,
        seed=seed,
    )

    medqa_ablation_source = stratified_sample(
        medqa_train,
        sample_size=min(1000, len(medqa_train)),
        label_field="answer_label",
        seed=seed,
    )
    medqa_ablation_records = [
        _canonical_record(row, "medqa_mcq", "train")
        for row in medqa_ablation_source
    ]
    sft_ablation_records = interleave_sft_records(
        medqa_ablation_records,
        pubmedqa_sft_records,
        seed=seed,
    )

    # Test isolation: include the training, validation and few-shot pools.
    validate_test_isolation(
        medqa_test,
        {
            "medqa_train": medqa_train,
            "medqa_validation": medqa_validation,
        },
    )
    validate_test_isolation(
        pubmedqa_test_source,
        {
            "pubmedqa_sft": pubmedqa_sft_source,
            "pubmedqa_dpo": pubmedqa_dpo_source,
            "pubmedqa_dev": pubmedqa_dev_source,
        },
    )

    # 5. Persist normalized records and preference pairs.
    artifacts: dict[str, list[dict[str, Any]]] = {
        "sft_train.jsonl": sft_train_records,
        "sft_validation.jsonl": sft_validation_records,
        "sft_train_ablation.jsonl": sft_ablation_records,
        "medqa_train.jsonl": medqa_train_records,
        "medqa_validation.jsonl": medqa_validation_records,
        "medqa_test.jsonl": medqa_test_records,
        "pubmedqa_sft.jsonl": pubmedqa_sft_records,
        "pubmedqa_dpo_pairs.jsonl": dpo_pairs,
        "pubmedqa_validation.jsonl": pubmedqa_validation_records,
        "pubmedqa_test.jsonl": pubmedqa_test_records,
    }
    for filename, records in artifacts.items():
        write_jsonl(records, output_dir / filename)

    manifest_dir = output_dir / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifests = {}
    for filename, records in artifacts.items():
        if filename.endswith("_pairs.jsonl"):
            continue
        key = filename.removesuffix(".jsonl")
        label_field = (
            "gold_label" if filename == "pubmedqa_dpo_pairs.jsonl" else "label"
        )
        manifests[key] = _write_manifest(
            manifest_dir / f"{key}.json",
            records,
            label_field=label_field,
        )

    manifests["pubmedqa_dpo_pairs"] = _write_manifest(
        manifest_dir / "pubmedqa_dpo_pairs.json",
        [
            {
                "example_id": row["example_id"],
                "label": row["gold_label"],
            }
            for row in dpo_pairs
        ],
    )

    # Source metadata and dataset fingerprints are recorded, never inferred.
    hf_revision = medqa_config.get("revision")
    source_revisions = {
        "medqa": {
            "dataset_id": medqa_config.get("dataset_id", "awinml/medqa"),
            "config": medqa_config.get("config", "questions"),
            "requested_revision": hf_revision,
            "revision_pinned": hf_revision is not None,
        },
        "pubmedqa": {
            "repository": git_info["repository_url"],
            "commit_sha": git_info["commit_sha"],
            "source_file": str(source_file.relative_to(repo_path)),
        },
    }

    def _fingerprint_records(records: Sequence[Mapping[str, Any]]) -> str:
        payload = json.dumps(
            list(records),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    fingerprints = {
        filename: _fingerprint_records(records)
        for filename, records in artifacts.items()
    }
    counts = {
        filename: len(records)
        for filename, records in artifacts.items()
    }
    distributions = {
        filename: label_distribution(records, "label")
        for filename, records in artifacts.items()
        if filename != "pubmedqa_dpo_pairs.jsonl"
    }
    distributions["pubmedqa_dpo_pairs.jsonl"] = label_distribution(
        [
            {"label": pair["gold_label"]}
            for pair in dpo_pairs
        ],
        "label",
    )

    quality_report = [
        "# Data Quality Report",
        "",
        "- MedQA official source splits retained; samples are deterministic and label-stratified.",
        "- PubMedQA PQA-L split reproduced using the official repository algorithm (seed 0).",
        "- PubMedQA SFT and DPO training examples are disjoint.",
        "- PubMedQA held-out test examples were excluded from training and validation.",
        "- Reference conclusions / long answers are not included in any model prompt.",
        "- All benchmark rows retain stable example IDs and task labels.",
        "",
        "## Artifact counts",
        "",
        "| Artifact | Rows |",
        "|---|---:|",
    ]
    quality_report.extend(
        f"| {filename} | {len(records)} |"
        for filename, records in artifacts.items()
    )
    quality_report.extend([
        "",
        "## Source revisions",
        "",
        f"- MedQA requested revision: {hf_revision or 'not pinned; resolved by Hugging Face at download time'}",
        f"- PubMedQA Git commit: {git_info['commit_sha']}",
        "",
        "## Label distributions",
        "",
    ])
    for filename, distribution in distributions.items():
        quality_report.append(f"- **{filename}:** {distribution}")
    (output_dir.parent.parent / "reports" / "data_quality_report.md").parent.mkdir(
        parents=True, exist_ok=True
    )
    (output_dir.parent.parent / "reports" / "data_quality_report.md").write_text(
        "\n".join(quality_report) + "\n",
        encoding="utf-8",
    )

    return {
        "counts": counts,
        "fingerprints": fingerprints,
        "source_revisions": source_revisions,
        "leakage_checks_passed": True,
        "leakage_checks": {
            "medqa_split_questions_disjoint": True,
            "pubmedqa_ids_pmids_questions_disjoint": True,
            "medqa_test_isolated": True,
            "pubmedqa_test_isolated": True,
        },
        "sampling_metadata": {
            "seed": seed,
            "pubmedqa_official_fold": int(
                pubmedqa_config.get("official_fold", 0)
            ),
            "pubmedqa_official_seed": int(
                pubmedqa_config.get("official_seed", 0)
            ),
            "medqa_label_distributions": {
                "train": label_distribution(medqa_train, "answer_label"),
                "validation": label_distribution(medqa_validation, "answer_label"),
                "test": label_distribution(medqa_test, "answer_label"),
            },
        },
        "artifact_paths": [
            str(output_dir),
            str(output_dir.parent.parent / "reports" / "data_quality_report.md"),
        ],
        "manifests": manifests,
    }
