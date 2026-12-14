
"""Run a configured DPO experiment starting from the selected SFT adapter."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

from medqa_project.config import load_config
from medqa_project.reproducibility import set_seed
from medqa_project.tracking.mlflow_utils import initialize_tracking
from medqa_project.training.train_dpo import train_dpo


logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run DPO alignment on the selected SFT adapter."
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to the DPO YAML configuration.",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument(
        "--sft-adapter",
        type=Path,
        default=None,
        help="Path to the SFT adapter selected using validation metrics.",
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        type=Path,
        default=None,
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--tracking-uri", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    args = parse_args()
    config: dict[str, Any] = load_config(args.config)

    seed = args.seed if args.seed is not None else config.get("seed", 42)
    run_name = args.run_name or config.get("run_name", "dpo_run")

    sft_adapter_path = args.sft_adapter or config.get("sft_adapter_path")

    set_seed(seed)

    logger.info("Configuration: %s", args.config)
    logger.info("Run name: %s", run_name)
    logger.info("Seed: %s", seed)

    if sft_adapter_path is not None:
        config["sft_adapter_path"] = str(sft_adapter_path)
        logger.info("SFT adapter: %s", sft_adapter_path)

    if args.dry_run:
        logger.info("Dry-run requested. Configuration loaded successfully.")
        logger.info("No model loading or DPO training was started.")
        return

    if not sft_adapter_path:
        raise ValueError(
            "An SFT adapter is required. Select the adapter using "
            "--sft-adapter or set sft_adapter_path in the DPO config."
        )

    if not Path(sft_adapter_path).exists():
        raise FileNotFoundError(
            f"SFT adapter path does not exist: {sft_adapter_path}"
        )

    initialize_tracking(tracking_uri=args.tracking_uri)

    train_dpo(
        config=config,
        run_name=run_name,
        resume_from_checkpoint=args.resume_from_checkpoint,
    )


if __name__ == "__main__":
    main()
