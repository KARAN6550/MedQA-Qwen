"""Select the SFT adapter using only the predeclared validation rule."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SELECTION_RUNS = ("sft_rank8", "sft_rank16")


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _read_summary(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"SFT run summary not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        result = json.load(file)
    required = ("validation", "adapter_path", "eval_loss")
    missing = [key for key in required if key not in result]
    if missing:
        raise ValueError(f"{path} is missing fields: {missing}")
    validation = result["validation"]
    for task in ("medqa", "pubmedqa"):
        if task not in validation or "accuracy" not in validation[task]:
            raise ValueError(f"{path} is missing {task} validation accuracy.")
    if not isinstance(result["eval_loss"], (int, float)):
        raise ValueError(f"{path} has no numeric evaluation loss.")
    adapter = resolve_path(result["adapter_path"])
    if not adapter.is_dir():
        raise FileNotFoundError(f"Adapter directory not found: {adapter}")
    medqa_acc = float(validation["medqa"]["accuracy"])
    pubmedqa_acc = float(validation["pubmedqa"]["accuracy"])
    return {
        "run_name": result.get("run_name", path.parent.name),
        "summary_path": str(path),
        "adapter_path": str(adapter),
        "medqa_validation_accuracy": medqa_acc,
        "pubmedqa_validation_accuracy": pubmedqa_acc,
        "mean_validation_accuracy": (medqa_acc + pubmedqa_acc) / 2.0,
        "eval_loss": float(result["eval_loss"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs",
        nargs="+",
        default=list(SELECTION_RUNS),
        help="SFT run directories under outputs/sft (ablation excluded by default).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/sft/selected_model.json"),
    )
    args = parser.parse_args()

    candidates = []
    for run_dir in args.runs:
        directory = resolve_path(Path("outputs/sft") / run_dir)
        candidates.append(_read_summary(directory / "sft_run_summary.json"))

    # Primary: equal-weight MedQA/PubMedQA validation accuracy.
    # Tie 1: MedQA validation accuracy. Tie 2: lower combined evaluation loss.
    ordered = sorted(
        candidates,
        key=lambda row: (
            -row["mean_validation_accuracy"],
            -row["medqa_validation_accuracy"],
            row["eval_loss"],
            row["run_name"],
        ),
    )
    selected = {
        "selection_rule": (
            "highest unweighted mean of MedQA and PubMedQA validation accuracy; "
            "tie-break by MedQA validation accuracy, then lower combined SFT eval loss"
        ),
        "selected": ordered[0],
        "candidates": ordered,
    }
    output_path = resolve_path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(selected, indent=2), encoding="utf-8")
    print(json.dumps(selected, indent=2))
    print(f"Selection saved to: {output_path}")


if __name__ == "__main__":
    main()
