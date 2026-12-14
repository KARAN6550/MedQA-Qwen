"""Deterministic DPO preference-pair construction for PubMedQA."""

import json
import random
from collections.abc import Iterable, Mapping
from typing import Any

from .prompts import (
    VALID_PUBMEDQA_LABELS,
    build_pubmedqa_messages,
    format_pubmedqa_target,
)


class DPOPairsError(ValueError):
    """Raised when DPO preference-pair construction fails."""


PREFERENCE_ORIGIN = "synthetic_from_expert_gold_label"


def _source_ids(
    records: Iterable[Mapping[str, Any]],
) -> tuple[set[str], set[str]]:
    """Extract example IDs and PMIDs from records."""

    example_ids = set()
    pmids = set()

    for record in records:
        example_id = record.get("example_id")
        pmid = record.get("pmid")

        if example_id is not None:
            example_ids.add(str(example_id))

        if pmid is not None:
            pmids.add(str(pmid))

    return example_ids, pmids


def build_dpo_pairs(
    records: Iterable[Mapping[str, Any]],
    seed: int = 42,
    expected_pairs: int = 250,
    sft_records: Iterable[Mapping[str, Any]] = (),
    dev_records: Iterable[Mapping[str, Any]] = (),
    test_records: Iterable[Mapping[str, Any]] = (),
) -> list[dict[str, Any]]:
    """Build deterministic synthetic preference pairs."""

    records = list(records)

    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise DPOPairsError("seed must be a non-negative integer.")

    if (
        isinstance(expected_pairs, bool)
        or not isinstance(expected_pairs, int)
        or expected_pairs <= 0
    ):
        raise DPOPairsError("expected_pairs must be a positive integer.")

    if len(records) != expected_pairs:
        raise DPOPairsError(
            f"Expected {expected_pairs} records, received {len(records)}."
        )

    # Check duplicate source identifiers.
    example_ids, pmids = _source_ids(records)

    if any(not record.get("example_id") for record in records):
        raise DPOPairsError("Every record must have an example_id.")

    if len(example_ids) != len(records):
        raise DPOPairsError("Duplicate example IDs detected.")

    record_pmids = [
        str(record["pmid"])
        for record in records
        if record.get("pmid") is not None
    ]

    if len(set(record_pmids)) != len(record_pmids):
        raise DPOPairsError("Duplicate PMIDs detected.")

    # Check leakage against other PubMedQA partitions.
    excluded_partitions = [
        list(sft_records),
        list(dev_records),
        list(test_records),
    ]

    for partition in excluded_partitions:
        excluded_ids, excluded_pmids = _source_ids(partition)

        if example_ids.intersection(excluded_ids):
            raise DPOPairsError(
                "Example ID overlap with SFT/dev/test partition."
            )

        if pmids.intersection(excluded_pmids):
            raise DPOPairsError(
                "PMID overlap with SFT/dev/test partition."
            )

    rng = random.Random(seed)
    pairs = []

    for record in records:
        question = record.get("question")
        context = record.get("context")
        gold_label = record.get("final_decision")

        if gold_label not in VALID_PUBMEDQA_LABELS:
            raise DPOPairsError(
                f"Invalid gold decision: {gold_label!r}"
            )

        # Construct the prompt exclusively from question and context.
        messages = build_pubmedqa_messages(
            question=question,
            context=context,
        )

        # Retain the actual conversation so the training layer can render
        # the shared system and user messages with Qwen's official template.
        prompt = messages[1]["content"]

        # Choose one deterministic incorrect decision.
        negative_labels = sorted(
            VALID_PUBMEDQA_LABELS - {gold_label}
        )
        rejected_label = rng.choice(negative_labels)

        example_id = str(record["example_id"])

        pair = {
            "example_id": example_id,
            "pmid": record.get("pmid"),
            "prompt": prompt,
            "messages": messages,
            "chosen": format_pubmedqa_target(gold_label),
            "rejected": format_pubmedqa_target(rejected_label),
            "gold_label": gold_label,
            "negative_label": rejected_label,
            "source": "pubmedqa_pqa_l",
            "preference_origin": PREFERENCE_ORIGIN,
            "construction_seed": seed,
            "preference_method": "deterministic_random_negative_label",
        }

        pairs.append(pair)

    validate_dpo_pairs(
        pairs,
        expected_pairs=expected_pairs,
    )

    return pairs


def validate_dpo_pairs(
    pairs: list[dict[str, Any]],
    expected_pairs: int = 250,
) -> bool:
    """Validate generated DPO preference pairs."""

    if len(pairs) != expected_pairs:
        raise DPOPairsError(
            f"Expected {expected_pairs} pairs, received {len(pairs)}."
        )

    example_ids = [
        pair.get("example_id")
        for pair in pairs
    ]

    if len(set(example_ids)) != len(example_ids):
        raise DPOPairsError("Duplicate example IDs found.")

    for pair in pairs:
        gold = pair.get("gold_label")
        negative = pair.get("negative_label")

        if gold not in VALID_PUBMEDQA_LABELS:
            raise DPOPairsError("Invalid gold label.")

        if negative not in VALID_PUBMEDQA_LABELS:
            raise DPOPairsError("Invalid rejected label.")

        if gold == negative:
            raise DPOPairsError(
                "Chosen and rejected labels cannot be identical."
            )

        expected_chosen = format_pubmedqa_target(gold)
        expected_rejected = format_pubmedqa_target(negative)

        if pair.get("chosen") != expected_chosen:
            raise DPOPairsError("Invalid chosen response format.")

        if pair.get("rejected") != expected_rejected:
            raise DPOPairsError("Invalid rejected response format.")

        if pair.get("preference_origin") != PREFERENCE_ORIGIN:
            raise DPOPairsError("Invalid preference origin.")

        if not pair.get("prompt"):
            raise DPOPairsError("Prompt cannot be empty.")
        messages = pair.get("messages")
        if (
            not isinstance(messages, list)
            or len(messages) != 2
            or messages[0].get("role") != "system"
            or messages[1].get("role") != "user"
        ):
            raise DPOPairsError(
                "DPO messages must contain the shared system prompt and "
                "one user question/context message."
            )
        user_prompt = messages[1].get("content", "")
        if not isinstance(user_prompt, str) or not user_prompt.strip():
            raise DPOPairsError("DPO user message must be non-empty.")
        if pair["prompt"] != user_prompt:
            raise DPOPairsError("DPO prompt must match its user message.")

    return True
