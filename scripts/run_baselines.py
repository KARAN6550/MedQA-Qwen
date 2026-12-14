
"""Run zero-shot, few-shot, and OpenAI baseline evaluations."""

import argparse
import json
import random
from pathlib import Path
from typing import Any

import torch
import yaml

from transformers import (
    AutoProcessor,
    AutoModelForMultimodalLM,
    BitsAndBytesConfig,
)

from medqa_project.evaluation.evaluate_local import evaluate_local
from medqa_project.evaluation.evaluate_openai import evaluate_openai
from medqa_project.tracking.mlflow_utils import (
    configure_tracking,
    start_mlflow_run,
    log_params,
    log_config_artifact,
    log_git_metadata,
    log_evaluation_summary,
    log_file,
)
from medqa_project.tracking.system_info import (
    collect_and_log_system_info,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TASKS = {
    "medqa": "medqa_mcq",
    "pubmedqa": "pubmedqa_evidence",
}


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file."""

    path = Path(path)

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    if not path.is_file():
        raise FileNotFoundError(f"Configuration not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError(f"Expected a YAML mapping in {path}.")

    return config


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load JSONL records and fail on malformed rows."""

    path = Path(path)

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    records = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSONL at {path}:{line_number}"
                ) from exc

            if not isinstance(record, dict):
                raise ValueError(
                    f"Expected an object at {path}:{line_number}"
                )

            records.append(record)

    if not records:
        raise ValueError(f"No records found in {path}.")

    return records


def _validate_records(
    records: list[dict[str, Any]],
    task_name: str,
    require_target: bool = False,
) -> None:
    """Check canonical record structure."""

    seen_ids = set()

    for index, record in enumerate(records):
        if record.get("task_name") != task_name:
            raise ValueError(
                f"Record {index} has the wrong task_name."
            )

        example_id = str(record.get("example_id", ""))

        if not example_id:
            raise ValueError(f"Record {index} has no example_id.")

        if example_id in seen_ids:
            raise ValueError(f"Duplicate example ID: {example_id}")

        seen_ids.add(example_id)

        messages = record.get("messages")

        if not isinstance(messages, list) or not messages:
            raise ValueError(
                f"Record {example_id} has invalid messages."
            )

        if messages[-1].get("role") != "user":
            raise ValueError(
                f"Record {example_id} must end with a user message."
            )

        if require_target:
            if not isinstance(record.get("target"), str):
                raise ValueError(
                    f"Training record {example_id} has no target."
                )


def select_few_shot_examples(
    train_records: list[dict[str, Any]],
    task_name: str,
    n_examples: int = 3,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Select a deterministic, task-matched training demonstration set."""

    candidates = [
        record
        for record in train_records
        if record.get("task_name") == task_name
    ]

    _validate_records(
        candidates,
        task_name,
        require_target=True,
    )

    if len(candidates) < n_examples:
        raise ValueError(
            f"Need {n_examples} few-shot examples for {task_name}; "
            f"found {len(candidates)}."
        )

    candidates = sorted(
        candidates,
        key=lambda record: str(record["example_id"]),
    )

    rng = random.Random(seed)
    return rng.sample(candidates, n_examples)


def build_few_shot_records(
    evaluation_records: list[dict[str, Any]],
    demonstrations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Insert training demonstrations into the messages of each test example.

    System instructions are included only once. Demonstrations contain
    their original user input and gold assistant target.
    """

    if not demonstrations:
        raise ValueError("Few-shot demonstrations are required.")

    prepared_records = []

    for record in evaluation_records:
        system_messages = [
            message["content"]
            for message in record["messages"]
            if message["role"] == "system"
        ]

        if len(system_messages) != 1:
            raise ValueError(
                f"{record['example_id']} must have exactly one system message."
            )

        system_content = system_messages[0]

        messages = [{
            "role": "system",
            "content": system_content,
        }]

        for demo in demonstrations:
            demo_systems = [
                message["content"]
                for message in demo["messages"]
                if message["role"] == "system"
            ]

            if demo_systems != [system_content]:
                raise ValueError(
                    "Few-shot and evaluation examples have different "
                    "system instructions."
                )

            user_messages = [
                message
                for message in demo["messages"]
                if message["role"] == "user"
            ]

            if len(user_messages) != 1:
                raise ValueError(
                    "Each demonstration must have exactly one user message."
                )

            messages.append(user_messages[0])

            messages.append({
                "role": "assistant",
                "content": demo["target"],
            })

        final_user_messages = [
            message
            for message in record["messages"]
            if message["role"] == "user"
        ]

        if len(final_user_messages) != 1:
            raise ValueError(
                f"{record['example_id']} must have exactly one user message."
            )

        messages.append(final_user_messages[0])

        prepared_records.append({
            **record,
            "messages": messages,
        })

    return prepared_records


def load_local_model(
    model_config: dict[str, Any],
):
    """Load the configured Qwen3.5-2B model for local inference."""

    model_id = model_config.get(
        "model_id",
        "Qwen/Qwen3.5-2B",
    )

    revision = model_config.get("model_revision")
    trust_remote_code = model_config.get("trust_remote_code", False)

    if not torch.cuda.is_available() and model_config.get(
        "load_in_4bit", True
    ):
        raise RuntimeError(
            "4-bit baseline inference requires a CUDA-enabled runtime "
            "with the configured bitsandbytes installation."
        )

    processor_kwargs = {
        "trust_remote_code": trust_remote_code,
    }

    model_kwargs = {
        "trust_remote_code": trust_remote_code,
        "device_map": "auto",
        "torch_dtype": torch.float16,
        "attn_implementation": model_config.get(
            "attn_implementation",
            "sdpa",
        ),
    }

    if revision:
        processor_kwargs["revision"] = revision
        model_kwargs["revision"] = revision

    if model_config.get("load_in_4bit", True):
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=model_config.get(
                "bnb_4bit_quant_type",
                "nf4",
            ),
            bnb_4bit_use_double_quant=model_config.get(
                "bnb_4bit_use_double_quant",
                True,
            ),
            bnb_4bit_compute_dtype=torch.float16,
        )

        model_kwargs["quantization_config"] = quantization_config

    print(f"Loading local baseline model: {model_id}")

    processor = AutoProcessor.from_pretrained(
        model_id,
        **processor_kwargs,
    )

    model = AutoModelForMultimodalLM.from_pretrained(
        model_id,
        **model_kwargs,
    )

    model.eval()

    return model, processor


def _log_evaluation_run(
    run_name: str,
    config: dict[str, Any],
    summary: dict[str, Any],
    model_id: str,
    repository_path: Path,
) -> None:
    """Log one baseline result using a dedicated MLflow run."""

    with start_mlflow_run(
        run_name=run_name,
        tags={"stage": "baseline_evaluation"},
    ):
        log_params({
            "model_id": model_id,
            "task_name": summary["task_name"],
            "num_examples": summary["num_evaluation_examples"]
            if "num_evaluation_examples" in summary
            else summary.get("attempted_examples"),
            "seed": config.get("seed", 42),
            "generation": config.get("generation", {}),
        })

        log_config_artifact(config)
        log_git_metadata(repository_path)

        collect_and_log_system_info(
            extra_metadata={
                "stage": "baseline_evaluation",
                "model_id": model_id,
                "task_name": summary["task_name"],
            }
        )

        log_evaluation_summary(summary)

        for artifact in summary.get("artifacts", {}).values():
            artifact_path = Path(artifact)

            if artifact_path.is_file():
                log_file(artifact_path, artifact_path="predictions")


def run_baselines(
    config: dict[str, Any],
    model_config: dict[str, Any],
    run_name: str,
    output_dir: Path,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute local zero-shot, few-shot, and optional OpenAI baselines."""

    data_config = config.get("data", {})

    train_records = load_jsonl(
        data_config.get(
            "sft_train",
            "data/processed/sft_train.jsonl",
        )
    )

    medqa_test = load_jsonl(
        data_config.get(
            "medqa_test",
            "data/processed/medqa_test.jsonl",
        )
    )

    pubmedqa_test = load_jsonl(
        data_config.get(
            "pubmedqa_test",
            "data/processed/pubmedqa_test.jsonl",
        )
    )

    _validate_records(
        [r for r in train_records if r.get("task_name") == TASKS["medqa"]],
        TASKS["medqa"],
        require_target=True,
    )

    _validate_records(
        [r for r in train_records if r.get("task_name") == TASKS["pubmedqa"]],
        TASKS["pubmedqa"],
        require_target=True,
    )

    _validate_records(medqa_test, TASKS["medqa"])
    _validate_records(pubmedqa_test, TASKS["pubmedqa"])

    seed = int(config.get("seed", 42))
    few_shot_count = int(config.get("few_shot", {}).get("n_examples", 3))

    medqa_demos = select_few_shot_examples(
        train_records,
        TASKS["medqa"],
        few_shot_count,
        seed,
    )

    pubmedqa_demos = select_few_shot_examples(
        train_records,
        TASKS["pubmedqa"],
        few_shot_count,
        seed,
    )

    medqa_few_shot = build_few_shot_records(
        medqa_test,
        medqa_demos,
    )

    pubmedqa_few_shot = build_few_shot_records(
        pubmedqa_test,
        pubmedqa_demos,
    )

    demonstration_ids = {
        "medqa": [r["example_id"] for r in medqa_demos],
        "pubmedqa": [r["example_id"] for r in pubmedqa_demos],
    }

    if dry_run:
        print("Baseline dry run passed.")
        print(f"MedQA train records: {sum(r['task_name'] == TASKS['medqa'] for r in train_records)}")
        print(f"PubMedQA train records: {sum(r['task_name'] == TASKS['pubmedqa'] for r in train_records)}")
        print(f"MedQA test records: {len(medqa_test)}")
        print(f"PubMedQA test records: {len(pubmedqa_test)}")
        print(f"Few-shot demonstration IDs: {demonstration_ids}")

        return {
            "status": "dry_run_passed",
            "demonstration_ids": demonstration_ids,
        }

    model, processor = load_local_model(model_config)

    model_id = model_config.get(
        "model_id",
        "Qwen/Qwen3.5-2B",
    )

    max_new_tokens = int(
        config.get("generation", {}).get("max_new_tokens", 64)
    )

    results = {
        "model_id": model_id,
        "demonstration_ids": demonstration_ids,
        "local": {},
        "openai": {},
    }

    local_tasks = {
        "medqa": (TASKS["medqa"], medqa_test, medqa_few_shot),
        "pubmedqa": (
            TASKS["pubmedqa"],
            pubmedqa_test,
            pubmedqa_few_shot,
        ),
    }

    for task_key, (task_name, zero_records, few_records) in local_tasks.items():
        for mode, evaluation_records in (
            ("zero_shot", zero_records),
            ("few_shot", few_records),
        ):
            baseline_name = f"{run_name}_qwen_{mode}"

            summary = evaluate_local(
                model=model,
                processor=processor,
                records=evaluation_records,
                task_name=task_name,
                output_dir=output_dir,
                run_name=baseline_name,
                model_id=model_id,
                max_new_tokens=max_new_tokens,
                seed=seed,
            )

            _log_evaluation_run(
                run_name=f"{baseline_name}_{task_key}",
                config=config,
                summary=summary,
                model_id=model_id,
                repository_path=PROJECT_ROOT,
            )

            results["local"][f"{mode}_{task_key}"] = summary

    # OpenAI is disabled unless explicitly enabled in the config.
    openai_config = config.get("openai", {})

    if openai_config.get("enabled", False):
        openai_model_id = openai_config.get(
            "openai_model_id",
            "gpt-6.3-astra",
        )

        for task_key, (_, zero_records, _) in local_tasks.items():
            openai_name = f"{run_name}_openai_zero_shot"

            summary = evaluate_openai(
                records=zero_records,
                task_name=TASKS[task_key],
                output_dir=output_dir,
                run_name=openai_name,
                config={
                    **openai_config,
                    "seed": seed,
                    "mlflow_run_id": None,
                },
            )

            _log_evaluation_run(
                run_name=f"{openai_name}_{task_key}",
                config=openai_config,
                summary=summary,
                model_id=openai_model_id,
                repository_path=PROJECT_ROOT,
            )

            results["openai"][f"zero_shot_{task_key}"] = summary
    else:
        print(
            "OpenAI baseline skipped. Set openai.enabled=true "
            "and configure the API budget to enable it."
        )

    summary_path = output_dir / f"{run_name}_baseline_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2, ensure_ascii=False, default=str)

    print(f"Baseline summary saved to: {summary_path}")

    return results


def build_argument_parser():
    """Build CLI arguments."""

    parser = argparse.ArgumentParser(
        description="Run Qwen3.5-2B and OpenAI benchmark baselines."
    )

    parser.add_argument(
        "--config",
        default="configs/baseline.yaml",
        help="Baseline YAML configuration.",
    )

    parser.add_argument(
        "--model-config",
        default="configs/model.yaml",
        help="Model YAML configuration.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--run-name",
        default="baseline",
    )

    parser.add_argument(
        "--output-dir",
        default="outputs/baselines",
    )

    parser.add_argument(
        "--tracking-uri",
        default="mlruns",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
    )

    return parser


def main():
    """CLI entry point."""

    args = build_argument_parser().parse_args()

    config = load_yaml(args.config)
    model_config = load_yaml(args.model_config)

    if args.seed is not None:
        config["seed"] = args.seed

    seed = int(config.get("seed", 42))
    config["seed"] = seed

    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir

    print(f"Seed: {seed}")
    print(f"Output directory: {output_dir}")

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
        tracking_uri=args.tracking_uri,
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
