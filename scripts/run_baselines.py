"""Run Qwen zero-/three-shot baselines and optional OpenAI low/high runs."""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
from pathlib import Path
from typing import Any

import yaml

from medqa_project.data.prepare import read_jsonl
from medqa_project.evaluation.evaluate_local import evaluate_local
from medqa_project.evaluation.evaluate_openai import evaluate_openai
from medqa_project.model.load import load_qwen35
from medqa_project.reproducibility import set_seed
from medqa_project.tracking.mlflow_utils import (
    configure_tracking,
    log_config_artifact,
    log_evaluation_summary,
    log_git_metadata,
    log_params,
    start_mlflow_run,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TASKS = {
    "medqa": ("medqa_mcq", "medqa_test.jsonl"),
    "pubmedqa": ("pubmedqa_evidence", "pubmedqa_test.jsonl"),
}
logger = logging.getLogger(__name__)


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_yaml(path: str | Path) -> dict[str, Any]:
    path = resolve_path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        result = yaml.safe_load(file)
    if not isinstance(result, dict):
        raise ValueError(f"Configuration must be a YAML mapping: {path}")
    return result


def _validate_records(
    records: list[dict[str, Any]],
    task_name: str,
    require_target: bool = False,
) -> None:
    if not records:
        raise ValueError(f"No records supplied for {task_name}.")
    seen = set()
    for index, record in enumerate(records):
        if record.get("task_name") != task_name:
            raise ValueError(f"Record {index} has an unexpected task name.")
        example_id = str(record.get("example_id", ""))
        if not example_id or example_id in seen:
            raise ValueError(f"Record {index} has a missing or duplicate ID.")
        seen.add(example_id)
        if not isinstance(record.get("messages"), list) or not record["messages"]:
            raise ValueError(f"Record {example_id} has invalid messages.")
        if record["messages"][-1].get("role") != "user":
            raise ValueError(f"Record {example_id} must end with a user message.")
        if not isinstance(record.get("label", record.get("gold_label")), str):
            raise ValueError(f"Record {example_id} has no gold label.")
        if require_target and not isinstance(record.get("target"), str):
            raise ValueError(f"Training record {example_id} has no target.")


def select_few_shot_examples(
    train_records: list[dict[str, Any]],
    task_name: str,
    n_examples: int = 3,
    seed: int = 42,
) -> list[dict[str, Any]]:
    candidates = [
        row for row in train_records
        if row.get("task_name") == task_name
    ]
    _validate_records(candidates, task_name, require_target=True)
    if len(candidates) < n_examples:
        raise ValueError(
            f"Need {n_examples} demonstrations for {task_name}; found {len(candidates)}."
        )
    candidates = sorted(candidates, key=lambda row: str(row["example_id"]))
    return random.Random(seed).sample(candidates, n_examples)


def build_few_shot_records(
    evaluation_records: list[dict[str, Any]],
    demonstrations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if not demonstrations:
        raise ValueError("Few-shot demonstrations are required.")
    result = []
    for record in evaluation_records:
        system_messages = [
            m["content"] for m in record["messages"] if m["role"] == "system"
        ]
        if len(system_messages) != 1:
            raise ValueError(f"{record['example_id']} must have one system message.")
        shared_system = system_messages[0]
        messages = [{"role": "system", "content": shared_system}]
        for demo in demonstrations:
            demo_systems = [
                m["content"] for m in demo["messages"] if m["role"] == "system"
            ]
            if demo_systems != [shared_system]:
                raise ValueError("Few-shot and evaluation system prompts differ.")
            demo_user = [m for m in demo["messages"] if m["role"] == "user"]
            if len(demo_user) != 1:
                raise ValueError("Each demonstration must contain one user message.")
            messages.extend([
                demo_user[0],
                {"role": "assistant", "content": demo["target"]},
            ])
        final_user = [m for m in record["messages"] if m["role"] == "user"]
        if len(final_user) != 1:
            raise ValueError(f"{record['example_id']} must have one user message.")
        messages.append(final_user[0])
        result.append({**record, "messages": messages})
    return result


def _log_evaluation_run(
    run_name: str,
    config: dict[str, Any],
    summary: dict[str, Any],
    model_id: str,
) -> None:
    with start_mlflow_run(
        run_name=run_name,
        tags={"stage": "baseline_evaluation", "task": summary["task_name"]},
    ):
        log_params({
            "model_id": model_id,
            "task_name": summary["task_name"],
            "num_examples": summary.get(
                "num_evaluation_examples",
                summary.get("attempted_examples"),
            ),
            "seed": config.get("seed", 42),
            "generation": config.get("generation", {}),
            "reasoning_effort": summary.get("generation_config", {}).get(
                "reasoning_effort"
            ),
        })
        log_config_artifact(config)
        log_git_metadata(PROJECT_ROOT)
        log_evaluation_summary(summary)


def _load_test_records(data_dir: Path) -> dict[str, list[dict[str, Any]]]:
    records = {}
    for task_key, (task_name, filename) in TASKS.items():
        rows = read_jsonl(data_dir / filename)
        _validate_records(rows, task_name)
        records[task_key] = rows
    return records


def _choose_shared_subset(
    records: list[dict[str, Any]],
    count: int,
    seed: int,
) -> list[dict[str, Any]]:
    if count < 1:
        raise ValueError("OpenAI shared subset size must be positive.")
    ordered = sorted(records, key=lambda row: str(row["example_id"]))
    if len(ordered) < count:
        raise ValueError(
            f"OpenAI shared subset requests {count} examples but only {len(ordered)} exist."
        )
    selected_ids = {
        str(row["example_id"])
        for row in random.Random(seed).sample(ordered, count)
    }
    return [row for row in ordered if str(row["example_id"]) in selected_ids]


def run_baselines(
    config: dict[str, Any],
    model_config: dict[str, Any],
    run_name: str,
    output_dir: Path,
    dry_run: bool = False,
) -> dict[str, Any]:
    seed = int(config.get("seed", 42))
    data_dir = resolve_path(config.get("data_dir", "data/processed"))
    train_records = read_jsonl(resolve_path(
        config.get("data", {}).get("sft_train", data_dir / "sft_train.jsonl")
    ))
    for task_name in ("medqa_mcq", "pubmedqa_evidence"):
        _validate_records(
            [row for row in train_records if row.get("task_name") == task_name],
            task_name,
            require_target=True,
        )
    test_records = _load_test_records(data_dir)
    n_shot = int(config.get("few_shot", {}).get("n_examples", 3))
    demonstrations = {
        task_key: select_few_shot_examples(
            train_records,
            task_name,
            n_examples=n_shot,
            seed=seed,
        )
        for task_key, (task_name, _) in TASKS.items()
    }
    few_shot = {
        key: build_few_shot_records(test_records[key], demonstrations[key])
        for key in TASKS
    }

    openai_config = dict(config.get("openai", {}))
    openai_enabled = bool(openai_config.get("enabled", False))
    shared_count = int(openai_config.get("shared_subset_per_task", 30))
    shared_records = {
        key: _choose_shared_subset(rows, shared_count, seed)
        for key, rows in test_records.items()
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    shared_manifest = {
        task_key: [row["example_id"] for row in rows]
        for task_key, rows in shared_records.items()
    }
    (output_dir / "openai_shared_subset_ids.json").write_text(
        json.dumps(shared_manifest, indent=2),
        encoding="utf-8",
    )

    if dry_run:
        logger.info(
            "Baseline dry-run passed: local tasks=%s; full test sizes=%s; "
            "few-shot=%s; OpenAI enabled=%s; shared OpenAI counts=%s",
            list(TASKS),
            {key: len(value) for key, value in test_records.items()},
            n_shot,
            openai_enabled,
            {key: len(value) for key, value in shared_records.items()},
        )
        return {"status": "dry_run_passed", "openai_shared_ids": shared_manifest}

    loaded = load_qwen35(model_config, training=False)
    max_new_tokens = int(config.get("generation", {}).get("max_new_tokens", 64))
    results: dict[str, Any] = {
        "model_id": loaded.model_id,
        "model_revision": loaded.model_revision,
        "few_shot_demonstration_ids": {
            key: [r["example_id"] for r in values]
            for key, values in demonstrations.items()
        },
        "openai_shared_subset_ids": shared_manifest,
        "local": {},
        "openai": {},
    }

    # Full fixed local benchmark: zero-shot and few-shot, each task separately.
    for task_key, (task_name, _) in TASKS.items():
        for mode, task_records in (
            ("zero_shot", test_records[task_key]),
            ("few_shot", few_shot[task_key]),
        ):
            current_name = f"{run_name}_qwen_{mode}_{task_key}"
            summary = evaluate_local(
                model=loaded.model,
                processor=loaded.processor,
                records=task_records,
                task_name=task_name,
                output_dir=output_dir,
                run_name=current_name,
                model_id=loaded.model_id,
                max_new_tokens=max_new_tokens,
                seed=seed,
            )
            _log_evaluation_run(current_name, config, summary, loaded.model_id)
            results["local"][f"{mode}_{task_key}"] = summary

    if openai_enabled:
        efforts = openai_config.get("reasoning_efforts", ["low", "high"])
        if not isinstance(efforts, list) or not efforts:
            raise ValueError("openai.reasoning_efforts must be a non-empty list.")
        if len(set(efforts)) != len(efforts) or any(
            effort not in {"low", "medium", "high", "xhigh"}
            for effort in efforts
        ):
            raise ValueError("OpenAI reasoning_efforts contains an invalid or duplicate effort.")

        results["comparison_subsets"] = {}

        allocation_fraction = float(
            openai_config.get("shared_budget_per_run_fraction", 0.25)
        )
        total_budget = float(
            os.getenv("MAX_OPENAI_USD", openai_config.get("max_openai_usd", 0))
        )
        if total_budget <= 0:
            raise ValueError("Set a positive MAX_OPENAI_USD before enabling OpenAI evaluation.")
        max_calls = len(TASKS) * len(efforts)
        per_call_budget = total_budget * allocation_fraction
        if per_call_budget * max_calls > total_budget + 1e-9:
            raise ValueError(
                "OpenAI shared_budget_per_run_fraction would allocate more than "
                "the configured total budget across effort/task runs."
            )

        for task_key, (task_name, _) in TASKS.items():
            for effort in efforts:
                current_name = f"{run_name}_openai_{effort}_{task_key}"
                call_config = {
                    **openai_config,
                    "openai_model_id": openai_config.get(
                        "openai_model_id", "gpt-6.3-astra"
                    ),
                    "max_openai_usd": per_call_budget,
                    "reasoning_effort": effort,
                    "seed": seed,
                    "mlflow_run_id": None,
                }
                # The evaluator also honours this environment variable; scope
                # it to this call so four comparisons share the total cap.
                previous_budget = os.environ.get("MAX_OPENAI_USD")
                os.environ["MAX_OPENAI_USD"] = str(per_call_budget)
                try:
                    summary = evaluate_openai(
                        records=shared_records[task_key],
                        task_name=task_name,
                        output_dir=output_dir,
                        run_name=current_name,
                        config=call_config,
                    )
                finally:
                    if previous_budget is None:
                        os.environ.pop("MAX_OPENAI_USD", None)
                    else:
                        os.environ["MAX_OPENAI_USD"] = previous_budget
                _log_evaluation_run(
                    current_name,
                    {**config, "openai": call_config},
                    summary,
                    call_config["openai_model_id"],
                )

                # API evaluation may stop at the smoke subset or at the
                # per-run budget guard. Match local predictions to the exact
                # IDs actually attempted, never to the larger requested set.
                api_prediction_path = Path(summary["artifacts"]["predictions"])
                api_predictions = read_jsonl(api_prediction_path)
                attempted_ids = {
                    str(row["example_id"]) for row in api_predictions
                }
                attempted_records = [
                    row for row in shared_records[task_key]
                    if str(row["example_id"]) in attempted_ids
                ]
                if not attempted_records:
                    raise RuntimeError(
                        f"No attempted OpenAI IDs found for {effort}/{task_key}."
                    )
                if {str(row["example_id"]) for row in attempted_records} != attempted_ids:
                    raise RuntimeError(
                        "OpenAI attempted IDs are not a subset of the selected shared manifest."
                    )

                matched_local_name = (
                    f"{run_name}_qwen_openai_{effort}_matched_{task_key}"
                )
                matched_local_summary = evaluate_local(
                    model=loaded.model,
                    processor=loaded.processor,
                    records=attempted_records,
                    task_name=task_name,
                    output_dir=output_dir,
                    run_name=matched_local_name,
                    model_id=loaded.model_id,
                    max_new_tokens=max_new_tokens,
                    seed=seed,
                )
                _log_evaluation_run(
                    matched_local_name,
                    config,
                    matched_local_summary,
                    loaded.model_id,
                )
                comparison_key = f"{effort}_{task_key}"
                results["comparison_subsets"][comparison_key] = sorted(attempted_ids)
                results["local"][f"openai_matched_{comparison_key}"] = matched_local_summary
                results["openai"][comparison_key] = summary
    else:
        logger.info(
            "OpenAI disabled. Set openai.enabled=true and provide the API key "
            "and MAX_OPENAI_USD to run the low/high effort comparisons."
        )

    summary_path = output_dir / f"{run_name}_baseline_summary.json"
    summary_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    return results


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--model-config", default="configs/model.yaml")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--run-name", default="baseline")
    parser.add_argument("--output-dir", default="outputs/baselines")
    parser.add_argument("--tracking-uri", default="mlruns")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> None:
    args = build_argument_parser().parse_args()
    config = load_yaml(args.config)
    model_config = load_yaml(args.model_config)
    if args.seed is not None:
        config["seed"] = args.seed
    config["seed"] = int(config.get("seed", 42))
    output_dir = resolve_path(args.output_dir)
    logger.info("Seed: %s", config["seed"])
    logger.info("Output directory: %s", output_dir)

    if args.dry_run:
        run_baselines(
            config=config,
            model_config=model_config,
            run_name=args.run_name,
            output_dir=output_dir,
            dry_run=True,
        )
        return

    configure_tracking(
        tracking_uri=resolve_path(args.tracking_uri),
        experiment_name="qwen35-medical-qa",
    )
    run_baselines(
        config=config,
        model_config=model_config,
        run_name=args.run_name,
        output_dir=output_dir,
        dry_run=False,
    )


if __name__ == "__main__":
    main()
