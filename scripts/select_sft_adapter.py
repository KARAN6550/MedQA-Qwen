"""Select the SFT run using the predeclared validation-only rule."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNS = (
    "sft_rank8",
    "sft_rank16",
    "sft_data_ablation_1000",
)
logger = logging.getLogger(__name__)


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _load_run(run_name: str, root: Path) -> dict[str, Any]:
    summary_path = root / run_name / "sft_run_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(
            f"Missing SFT run summary: {summary_path}. "
            "Run all configured SFT jobs before selection."
        )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    validation = summary.get("validation", {})
    medqa_accuracy = validation.get("medqa", {}).get("accuracy")
    pubmedqa_accuracy = validation.get("pubmedqa", {}).get("accuracy")
    eval_loss = summary.get("eval_loss")
    adapter_path = summary.get("adapter_path")

    if medqa_accuracy is None or pubmedqa_accuracy is None:
        raise ValueError(
            f"{run_name} is missing MedQA or PubMedQA validation accuracy."
        )
    if eval_loss is None:
        raise ValueError(f"{run_name} is missing its validation eval_loss.")
    if not adapter_path:
        raise ValueError(f"{run_name} has no saved adapter_path.")

    adapter = resolve_path(adapter_path)
    if not adapter.is_dir():
        raise FileNotFoundError(
            f"{run_name} adapter path does not exist: {adapter}"
        )

    mean_accuracy = (
        float(medqa_accuracy) + float(pubmedqa_accuracy)
    ) / 2.0
    return {
        "run_name": run_name,
        "adapter_path": str(adapter),
        "medqa_validation_accuracy": float(medqa_accuracy),
        "pubmedqa_validation_accuracy": float(pubmedqa_accuracy),
        "mean_validation_accuracy": mean_accuracy,
        "validation_loss": float(eval_loss),
        "summary_path": str(summary_path),
        "mlflow_run_id": summary.get("mlflow_run_id"),
    }


def select_best(runs: list[dict[str, Any]]) -> dict[str, Any]:
    if not runs:
        raise ValueError("No SFT runs were supplied.")
    ordered = sorted(
        runs,
        key=lambda row: (
            -row["mean_validation_accuracy"],
            -row["medqa_validation_accuracy"],
            row["validation_loss"],
            row["run_name"],
        ),
    )
    return ordered[0]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sft-root",
        type=Path,
        default=Path("outputs/sft"),
    )
    parser.add_argument(
        "--runs",
        nargs="+",
        default=list(DEFAULT_RUNS),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/selected_sft/selected_sft.json"),
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    args = parse_args()
    sft_root = resolve_path(args.sft_root)
    output_path = resolve_path(args.output)

    run_results = [
        _load_run(run_name, sft_root)
        for run_name in args.runs
    ]
    winner = select_best(run_results)
    result = {
        "selection_rule": (
            "Maximize equally weighted mean MedQA/PubMedQA validation accuracy; "
            "tie-break by MedQA validation accuracy, then lower combined validation loss."
        ),
        "selected": winner,
        "all_runs": run_results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.info("Selected SFT run: %s", winner["run_name"])
    logger.info("Adapter: %s", winner["adapter_path"])
    logger.info(
        "Validation accuracies: MedQA=%.4f PubMedQA=%.4f mean=%.4f",
        winner["medqa_validation_accuracy"],
        winner["pubmedqa_validation_accuracy"],
        winner["mean_validation_accuracy"],
    )
    logger.info("Selection record: %s", output_path)


if __name__ == "__main__":
    main()
