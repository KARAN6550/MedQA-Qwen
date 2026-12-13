"""Dataset preparation, deterministic sampling, and JSONL utilities."""

import json
import os
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


class DataPreparationError(ValueError):
    """Raised when dataset preparation fails."""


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

    groups = defaultdict(list)
    seen_ids = set()

    for record in records:
        if label_field not in record:
            raise DataPreparationError(
                f"Missing label field: {label_field}"
            )

        example_id = record.get(id_field)

        if not isinstance(example_id, str) or not example_id.strip():
            raise DataPreparationError(
                f"Invalid or missing example ID: {id_field}"
            )

        if example_id in seen_ids:
            raise DataPreparationError(
                f"Duplicate example ID: {example_id}"
            )

        seen_ids.add(example_id)
        groups[str(record[label_field])].append(dict(record))

    total = len(records)

    # Calculate proportional allocations.
    allocations = {}
    remainders = {}

    for label, group in groups.items():
        exact_quota = sample_size * len(group) / total
        allocations[label] = int(exact_quota)
        remainders[label] = exact_quota - allocations[label]

    # Distribute remaining samples using largest remainders.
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
        group = sorted(
            groups[label],
            key=lambda record: record[id_field],
        )

        count = allocations[label]

        if count:
            selected.extend(rng.sample(group, count))

    return sorted(
        selected,
        key=lambda record: record[id_field],
    )


def interleave_sft_records(
    medqa_records: Sequence[Mapping[str, Any]],
    pubmedqa_records: Sequence[Mapping[str, Any]],
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministically interleave MedQA and PubMedQA records."""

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
            pub_idx / len(pubmedqa)
            if pub_idx < len(pubmedqa)
            else float("inf")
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

    distribution = {}

    for record in records:
        if label_field not in record:
            raise DataPreparationError(
                f"Missing label field: {label_field}"
            )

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
