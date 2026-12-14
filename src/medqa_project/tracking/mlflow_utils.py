
"""Centralized MLflow experiment tracking utilities."""

from contextlib import contextmanager
from pathlib import Path
from typing import Any
import json
import math
import subprocess

import mlflow
import yaml


DEFAULT_EXPERIMENT_NAME = "qwen35-medical-qa"


def configure_tracking(
    tracking_uri: str | Path | None = None,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
) -> str:
    """
    Configure MLflow tracking and select the project experiment.

    A local directory is converted into a file-based tracking URI.
    An explicit URI such as sqlite:///... or https://... is preserved.
    """

    if not experiment_name or not experiment_name.strip():
        raise ValueError("Experiment name cannot be empty.")

    if tracking_uri is not None:
        if isinstance(tracking_uri, Path):
            uri = tracking_uri.expanduser().resolve().as_uri()
        else:
            uri = str(tracking_uri).strip()

            if not uri:
                raise ValueError("Tracking URI cannot be empty.")

            if "://" not in uri:
                uri = Path(uri).expanduser().resolve().as_uri()

        mlflow.set_tracking_uri(uri)

    experiment = mlflow.set_experiment(experiment_name)

    print(f"MLflow tracking URI: {mlflow.get_tracking_uri()}")
    print(f"MLflow experiment: {experiment.name}")
    print(f"MLflow experiment ID: {experiment.experiment_id}")

    return experiment.experiment_id


@contextmanager
def start_mlflow_run(
    run_name: str,
    tags: dict[str, Any] | None = None,
    nested: bool = False,
    run_id: str | None = None,
):
    """
    Start an MLflow run as a context manager.

    The run is automatically marked finished on success and failed
    if an exception escapes the context.
    """

    if not run_name or not run_name.strip():
        raise ValueError("Run name cannot be empty.")

    normalized_tags = {
        str(key): str(value)
        for key, value in (tags or {}).items()
        if value is not None
    }

    with mlflow.start_run(
        run_name=run_name,
        tags=normalized_tags,
        nested=nested,
        run_id=run_id,
    ) as run:
        print(f"MLflow run name: {run_name}")
        print(f"MLflow run ID: {run.info.run_id}")

        yield run


def _serialize_param(value: Any) -> str:
    """Convert a parameter value into a bounded MLflow string."""

    if isinstance(value, Path):
        serialized = str(value)
    elif isinstance(value, (dict, list, tuple, set)):
        if isinstance(value, set):
            value = sorted(value)
        serialized = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )
    elif value is None:
        serialized = "null"
    else:
        serialized = str(value)

    if len(serialized) > 5500:
        raise ValueError(
            "MLflow parameter value exceeds the safe length limit. "
            "Log the full value as an artifact instead."
        )

    return serialized


def log_params(
    params: dict[str, Any],
    prefix: str = "",
) -> None:
    """
    Log scalar and structured parameters.

    Nested configuration dictionaries are flattened into dotted keys.
    """

    if not params:
        return

    flattened = {}

    def flatten(current: dict[str, Any], parent_key: str = ""):
        for key, value in current.items():
            key = str(key)
            full_key = (
                f"{parent_key}.{key}"
                if parent_key
                else key
            )

            if isinstance(value, dict):
                flatten(value, full_key)
            else:
                flattened[full_key] = _serialize_param(value)

    flatten(params, prefix)

    for key in flattened:
        if len(key) > 250:
            raise ValueError(
                f"MLflow parameter key exceeds 250 characters: {key}"
            )

    mlflow.log_params(flattened)


def _flatten_numeric_metrics(
    metrics: dict[str, Any],
    prefix: str = "",
) -> dict[str, float]:
    """Flatten nested numeric metrics and discard invalid values."""

    flattened = {}

    for key, value in metrics.items():
        full_key = (
            f"{prefix}.{key}"
            if prefix
            else str(key)
        )

        if isinstance(value, dict):
            flattened.update(
                _flatten_numeric_metrics(value, full_key)
            )
            continue

        if isinstance(value, bool):
            continue

        if isinstance(value, (int, float)):
            numeric_value = float(value)

            if math.isfinite(numeric_value):
                flattened[full_key] = numeric_value

    return flattened


def log_metrics(
    metrics: dict[str, Any],
    step: int | None = None,
    prefix: str = "",
) -> None:
    """
    Log finite numeric metrics.

    Nested dictionaries are flattened. Non-numeric values, confusion
    matrices, strings, and missing values are not logged as metrics.
    """
    flattened = _flatten_numeric_metrics(metrics, prefix)

    if not flattened:
        print("No finite numeric metrics to log.")
        return

    mlflow.log_metrics(flattened, step=step)


def log_metric_history(
    history: list[dict[str, Any]],
    step_key: str = "step",
) -> None:
    """
    Log a sequence of training/evaluation metric dictionaries.

    Intended for trainer history records such as:
      {"loss": 0.5, "step": 10}
      {"eval_loss": 0.4, "step": 20}
    """

    if not history:
        return

    for record in history:
        if not isinstance(record, dict):
            continue

        step = record.get(step_key)

        if step is not None:
            step = int(step)

        metrics = {
            key: value
            for key, value in record.items()
            if key != step_key
        }

        log_metrics(metrics, step=step)


def log_config_artifact(
    config: dict[str, Any],
    artifact_name: str = "resolved_config.yaml",
) -> None:
    """Save the resolved configuration as a YAML artifact."""

    if not isinstance(config, dict):
        raise TypeError("Configuration must be a dictionary.")

    yaml_text = yaml.safe_dump(
        config,
        sort_keys=False,
        allow_unicode=True,
    )

    mlflow.log_text(yaml_text, artifact_name)


def log_dict_artifact(
    data: dict[str, Any] | list[Any],
    artifact_name: str,
) -> None:
    """Log a JSON-compatible dictionary or list as an artifact."""

    mlflow.log_dict(data, artifact_name)


def log_file(
    file_path: str | Path,
    artifact_path: str | None = None,
) -> None:
    """Log one existing file as an MLflow artifact."""

    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Artifact file does not exist: {file_path}"
        )

    mlflow.log_artifact(
        str(file_path),
        artifact_path=artifact_path,
    )


def log_directory(
    directory_path: str | Path,
    artifact_path: str | None = None,
) -> None:
    """Log all files inside an existing directory."""

    directory_path = Path(directory_path)

    if not directory_path.is_dir():
        raise FileNotFoundError(
            f"Artifact directory does not exist: {directory_path}"
        )

    mlflow.log_artifacts(
        str(directory_path),
        artifact_path=artifact_path,
    )


def log_evaluation_summary(
    summary: dict[str, Any],
    artifact_name: str = "evaluation_summary.json",
    metric_prefix: str | None = None,
) -> None:
    """
    Log an evaluation summary as an artifact and numeric metrics.

    The full summary is retained as JSON. Only numeric metrics are
    forwarded to the MLflow metric store.
    """

    if not isinstance(summary, dict):
        raise TypeError("Evaluation summary must be a dictionary.")

    log_dict_artifact(summary, artifact_name)

    metrics = summary.get("metrics", {})

    if metrics:
        log_metrics(metrics, prefix=metric_prefix or "")


def log_git_metadata(
    repository_path: str | Path = ".",
) -> dict[str, Any]:
    """
    Record the current Git commit and worktree state.

    If the directory is not a Git repository, record that explicitly.
    """

    repository_path = Path(repository_path).resolve()

    def run_git(*args: str) -> str | None:
        result = subprocess.run(
            ["git", *args],
            cwd=repository_path,
            capture_output=True,
            text=True,
            check=False,
        )

        if result.returncode != 0:
            return None

        return result.stdout.strip()

    commit = run_git("rev-parse", "HEAD")
    status = run_git("status", "--porcelain")

    metadata = {
        "git.commit": commit or "unknown",
        "git.dirty": (
            str(bool(status))
            if status is not None
            else "unknown"
        ),
    }

    mlflow.set_tags(metadata)

    return {
        "commit": commit,
        "dirty": bool(status) if status is not None else None,
    }


def log_run_metadata(
    metadata: dict[str, Any],
) -> None:
    """
    Log general run metadata as MLflow tags.

    Tags are intended for searchable metadata, not large artifacts.
    """

    if not isinstance(metadata, dict):
        raise TypeError("Run metadata must be a dictionary.")

    normalized = {
        str(key): str(value)
        for key, value in metadata.items()
        if value is not None
    }

    if normalized:
        mlflow.set_tags(normalized)


def get_active_run_id() -> str:
    """Return the current active MLflow run ID."""
    run = mlflow.active_run()

    if run is None:
        raise RuntimeError("There is no active MLflow run.")

    return run.info.run_id
