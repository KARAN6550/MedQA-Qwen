
"""Evaluate the base model or a saved adapter on fixed test manifests."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

from peft import PeftModel

from medqa_project.config import load_config
from medqa_project.model.load import load_local_model
from medqa_project.reproducibility import set_seed
from medqa_project.tracking.mlflow_utils import initialize_tracking
from medqa_project.evaluation.evaluate_local import evaluate_local
from medqa_project.evaluation.evaluate_openai import evaluate_openai


logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate saved model states on fixed test data."
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to the evaluation configuration.",
    )
    parser.add_argument(
        "--split",
        choices=["validation", "test"],
        default="test",
    )
    parser.add_argument(
        "--model-state",
        choices=["base", "sft", "dpo", "openai"],
        default="base",
        help="Model state to evaluate.",
    )
    parser.add_argument(
        "--adapter-path",
        type=Path,
        default=None,
        help="Path to a saved SFT or DPO adapter.",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/evaluations"),
    )
    parser.add_argument("--tracking-uri", type=str, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def validate_inputs(
    config: dict[str, Any],
    split: str,
    model_state: str,
    adapter_path: Path | None,
) -> None:
    if model_state in {"sft", "dpo"} and adapter_path is None:
        raise ValueError(
            f"--adapter-path is required for model-state '{model_state}'."
        )

    if adapter_path is not None and not adapter_path.exists():
        raise FileNotFoundError(
            f"Adapter path does not exist: {adapter_path}"
        )

    data_config = config.get("data", {})
    split_key = f"{split}_data"

    # Validate configured data paths when they are provided.
    for task in ("medqa", "pubmedqa"):
        path_value = data_config.get(f"{task}_{split}")
        if path_value is not None and not Path(path_value).exists():
            raise FileNotFoundError(
                f"Missing {task} {split} data file: {path_value}"
            )


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    args = parse_args()
    config: dict[str, Any] = load_config(args.config)

    seed = args.seed if args.seed is not None else config.get("seed", 42)
    run_name = args.run_name or (
        f"{args.model_state}_{args.split}_evaluation"
    )

    set_seed(seed)

    validate_inputs(
        config=config,
        split=args.split,
        model_state=args.model_state,
        adapter_path=args.adapter_path,
    )

    logger.info("Configuration: %s", args.config)
    logger.info("Model state: %s", args.model_state)
    logger.info("Split: %s", args.split)
    logger.info("Run name: %s", run_name)

    output_dir = args.output_dir / run_name

    if args.dry_run:
        logger.info("Dry-run validation completed.")
        logger.info("No model was loaded and no API request was made.")
        logger.info("Expected output directory: %s", output_dir)
        return

    initialize_tracking(tracking_uri=args.tracking_uri)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.model_state == "openai":
        evaluate_openai(
            config=config,
            split=args.split,
            output_dir=output_dir,
            run_name=run_name,
        )
        return

    model, processor = load_local_model(
        config_path="configs/model.yaml"
    )

    if args.adapter_path is not None:
        model = PeftModel.from_pretrained(
            model,
            str(args.adapter_path),
            is_trainable=False,
        )

    evaluate_local(
        model=model,
        processor=processor,
        config=config,
        split=args.split,
        output_dir=output_dir,
        run_name=run_name,
    )


if __name__ == "__main__":
    main()
