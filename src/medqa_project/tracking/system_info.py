
"""Runtime hardware and software diagnostics for reproducible experiments."""

from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any
import json
import platform
import subprocess
import sys


TRACKED_PACKAGES = {
    "torch": "torch",
    "transformers": "transformers",
    "accelerate": "accelerate",
    "bitsandbytes": "bitsandbytes",
    "peft": "peft",
    "trl": "trl",
    "datasets": "datasets",
    "evaluate": "evaluate",
    "scikit_learn": "scikit-learn",
    "mlflow": "mlflow",
    "pydantic": "pydantic",
    "huggingface_hub": "huggingface-hub",
    "openai": "openai",
}


def _get_package_versions() -> dict[str, str | None]:
    """Return installed versions of the project's important packages."""

    versions = {}

    for import_name, package_name in TRACKED_PACKAGES.items():
        try:
            versions[import_name] = version(package_name)
        except PackageNotFoundError:
            versions[import_name] = None

    return versions


def _get_torch_info() -> dict[str, Any]:
    """Collect PyTorch and CUDA device information."""

    try:
        import torch
    except ImportError:
        return {
            "available": False,
            "error": "PyTorch is not installed.",
            "cuda_available": False,
            "cuda_version": None,
            "devices": [],
        }

    info = {
        "available": True,
        "version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count(),
        "devices": [],
    }

    if not torch.cuda.is_available():
        return info

    for device_index in range(torch.cuda.device_count()):
        properties = torch.cuda.get_device_properties(device_index)

        device_info = {
            "index": device_index,
            "name": properties.name,
            "compute_capability": (
                f"{properties.major}.{properties.minor}"
            ),
            "total_memory_gb": round(
                properties.total_memory / (1024**3), 2
            ),
            "allocated_memory_gb": None,
            "reserved_memory_gb": None,
            "free_memory_gb": None,
            "runtime_total_memory_gb": None,
        }

        try:
            with torch.cuda.device(device_index):
                free_bytes, total_bytes = torch.cuda.mem_get_info()

                device_info["free_memory_gb"] = round(
                    free_bytes / (1024**3), 2
                )
                device_info["runtime_total_memory_gb"] = round(
                    total_bytes / (1024**3), 2
                )
                device_info["allocated_memory_gb"] = round(
                    torch.cuda.memory_allocated(device_index) / (1024**3),
                    2,
                )
                device_info["reserved_memory_gb"] = round(
                    torch.cuda.memory_reserved(device_index) / (1024**3),
                    2,
                )

        except RuntimeError as exc:
            device_info["memory_query_error"] = str(exc)

        info["devices"].append(device_info)

    return info


def _get_nvidia_smi() -> dict[str, Any]:
    """Collect NVIDIA GPU information using nvidia-smi when available."""

    command = [
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )

        if result.returncode == 0:
            return {
                "available": True,
                "return_code": 0,
                "gpu_query_output": result.stdout.strip(),
                "error": None,
            }

        # Retain the diagnostic output if the structured query fails.
        fallback = subprocess.run(
            ["nvidia-smi"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )

        return {
            "available": fallback.returncode == 0,
            "return_code": fallback.returncode,
            "gpu_query_output": None,
            "fallback_output": fallback.stdout.strip(),
            "error": result.stderr.strip() or fallback.stderr.strip(),
        }

    except FileNotFoundError:
        return {
            "available": False,
            "gpu_query_output": None,
            "error": "nvidia-smi was not found.",
        }

    except subprocess.TimeoutExpired:
        return {
            "available": False,
            "gpu_query_output": None,
            "error": "nvidia-smi timed out.",
        }


def _get_environment_info() -> dict[str, Any]:
    """Collect basic operating-system and Python runtime information."""

    return {
        "python_version": sys.version,
        "python_executable": sys.executable,
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "system": platform.system(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "working_directory": str(Path.cwd()),
        "runtime_command": " ".join(sys.argv),
        "colab_runtime": bool(
            "COLAB_RELEASE_TAG" in __import__("os").environ
        ),
    }


def collect_system_info(
    extra_metadata: dict[str, Any] | None = None,
    include_nvidia_smi: bool = True,
) -> dict[str, Any]:
    """
    Collect a reproducibility snapshot of the current runtime.

    extra_metadata can contain experiment-specific information such as:
      - model_id
      - model_revision
      - tokenizer_revision
      - dataset_revisions
      - dataset_fingerprints
      - git_commit
    """

    metadata = extra_metadata or {}

    if not isinstance(metadata, dict):
        raise TypeError("extra_metadata must be a dictionary.")

    info = {
        "collected_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": _get_environment_info(),
        "packages": _get_package_versions(),
        "pytorch": _get_torch_info(),
        "nvidia_smi": (
            _get_nvidia_smi()
            if include_nvidia_smi
            else None
        ),
        "experiment_metadata": metadata,
    }

    return info


def print_system_info(
    system_info: dict[str, Any] | None = None,
) -> None:
    """Print a readable JSON representation of the runtime snapshot."""

    if system_info is None:
        system_info = collect_system_info()

    print(
        json.dumps(
            system_info,
            indent=2,
            ensure_ascii=False,
            default=str,
        )
    )


def save_system_info(
    system_info: dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Save a runtime snapshot as a JSON artifact."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = output_path.with_suffix(
        output_path.suffix + ".tmp"
    )

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(
            system_info,
            file,
            indent=2,
            ensure_ascii=False,
            default=str,
        )
        file.write("\n")

    temporary_path.replace(output_path)

    return output_path


def log_system_info(
    system_info: dict[str, Any],
    artifact_name: str = "system_info.json",
) -> None:
    """Log the runtime snapshot to the active MLflow run."""

    import mlflow

    if mlflow.active_run() is None:
        raise RuntimeError(
            "An active MLflow run is required to log system information."
        )

    mlflow.log_dict(system_info, artifact_name)


def collect_and_log_system_info(
    extra_metadata: dict[str, Any] | None = None,
    artifact_name: str = "system_info.json",
) -> dict[str, Any]:
    """Collect, print, and log one runtime snapshot."""

    info = collect_system_info(extra_metadata=extra_metadata)

    print_system_info(info)
    log_system_info(info, artifact_name=artifact_name)

    return info
