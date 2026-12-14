
"""Run a configured QLoRA supervised fine-tuning experiment."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from medqa_project.config import load_config
from medqa_project.reproducibility import set_seed
from medqa_project.model.load import load_local_model
from medqa_project.model.peft import prepare_lora_model
from medqa_project.training.train_sft import train_sft
from medqa_project.tracking.mlflow_utils import initialize_tracking


logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a QLoRA SFT experiment."
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to the SFT YAML configuration.",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument(
        "--resume-from-checkpoint",
        type=Path,
        default=None,
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--tracking-uri",
        type=str,
        default=None,
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    args = parse_args()

    config = load_config(args.config)
    seed = args.seed if args.seed is not None else config.get("seed", 42)
    run_name = args.run_name or config.get("run_name", "sft_run")

    set_seed(seed)

    logger.info("Configuration: %s", args.config)
    logger.info("Run name: %s", run_name)
    logger.info("Seed: %s", seed)

    if args.dry_run:
        logger.info("Dry-run requested. Configuration loaded successfully.")
        logger.info("No model loading or training was started.")
        return

    initialize_tracking(tracking_uri=args.tracking_uri)

    model, processor = load_local_model(
        config_path="configs/model.yaml"
    )

    model = prepare_lora_model(
        model=model,
        config=config,
    )

    train_sft(
        model=model,
        processor=processor,
        config=config,
        run_name=run_name,
        resume_from_checkpoint=args.resume_from_checkpoint,
    )


if __name__ == "__main__":
    main()
