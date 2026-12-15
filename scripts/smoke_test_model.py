"""Load Qwen3.5, inspect LoRA targets, and run the one-step SFT smoke test."""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

# Use the tested PyTorch fallback kernels for Qwen3.5 on the Colab T4.
os.environ["USE_HUB_KERNELS"] = "0"

from medqa_project.config import load_config
from medqa_project.data.prepare import read_jsonl
from medqa_project.evaluation.generate import generate_one
from medqa_project.evaluation.parse import parse_generation
from medqa_project.model.load import load_qwen35
from medqa_project.model.peft import prepare_lora_model
from medqa_project.reproducibility import set_seed
from medqa_project.training.train_sft import smoke_test_sft

PROJECT_ROOT = Path(__file__).resolve().parents[1]
logger = logging.getLogger(__name__)


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", type=Path, default=Path("configs/model.yaml"))
    parser.add_argument("--lora-config", type=Path, default=Path("configs/sft_rank8.yaml"))
    parser.add_argument("--sample-data", type=Path, default=Path("data/processed/sft_train.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/smoke_test"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()
    model_config = load_config(resolve_path(args.model_config))
    lora_config = load_config(resolve_path(args.lora_config))
    sample_path = resolve_path(args.sample_data)
    output_dir = resolve_path(args.output_dir)

    set_seed(args.seed)
    records = read_jsonl(sample_path)
    if not records:
        raise ValueError("Smoke-test sample data is empty.")
    sample = records[0]
    if not isinstance(sample.get("target"), str):
        raise ValueError("Smoke-test record does not contain the canonical SFT target.")
    if args.dry_run:
        logger.info("Model smoke-test dry run passed for example_id=%s", sample["example_id"])
        return

    loaded = load_qwen35(model_config, training=True)
    model, target_report = prepare_lora_model(model=loaded.model, config=lora_config)
    result = smoke_test_sft(
        model=model,
        processor=loaded.processor,
        sample_record=sample,
        config={**lora_config, "seed": args.seed},
        output_dir=output_dir,
    )

    # Verify that the loaded model can generate a task-valid JSON response.
    # This is a format smoke test only; prediction accuracy is not assessed.
    generation = generate_one(
        model=model,
        processor=loaded.processor,
        messages=sample["messages"],
        max_new_tokens=64,
    )
    parsed_generation = parse_generation(
        raw_generation=generation["raw_generation"],
        task_name=sample["task_name"],
    )
    if not parsed_generation["is_valid"]:
        raise RuntimeError(
            "Qwen generation smoke test did not produce a valid task JSON "
            f"response: {parsed_generation['parse_error']}; "
            f"raw={generation['raw_generation']!r}"
        )

    summary = {
        "model_id": loaded.model_id,
        "model_revision": loaded.model_revision,
        "quantization": loaded.quantization,
        "target_report": target_report.to_dict(),
        "smoke_test": result,
        "generation_smoke_test": {
            "is_valid": parsed_generation["is_valid"],
            "prediction": parsed_generation["prediction"],
            "raw_generation": generation["raw_generation"],
            "generation_config": generation["generation_config"],
            "prompt_hash": generation["prompt_hash"],
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "model_smoke_test.json"
    path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    logger.info("Model smoke test passed. Summary: %s", path)


if __name__ == "__main__":
    main()
