"""Utilities for reproducible experiments and environment tracking."""

import hashlib
import importlib.metadata
import json
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def set_global_seed(seed: int = 42, deterministic: bool = False) -> None:
    """Set random seeds across Python, NumPy, and PyTorch."""

    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer.")

    random.seed(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch

        torch.manual_seed(seed)

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            torch.use_deterministic_algorithms(True)

    except ImportError:
        pass


def get_git_info() -> dict[str, Any]:
    """Collect Git commit and working-tree information."""

    def run_git_command(*args: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", *args],
                capture_output=True,
                text=True,
                check=True,
                timeout=10,
            )
            return result.stdout.strip()
        except (subprocess.SubprocessError, FileNotFoundError):
            return None

    return {
        "commit_sha": run_git_command("rev-parse", "HEAD"),
        "branch": run_git_command("branch", "--show-current"),
        "worktree_dirty": (
            bool(run_git_command("status", "--porcelain"))
            if run_git_command("rev-parse", "--is-inside-work-tree") == "true"
            else None
        ),
    }


def get_package_versions() -> dict[str, str | None]:
    """Collect installed versions of important project dependencies."""

    packages = [
        "torch",
        "transformers",
        "accelerate",
        "bitsandbytes",
        "peft",
        "trl",
        "datasets",
        "numpy",
        "scikit-learn",
        "mlflow",
        "pydantic",
        "huggingface-hub",
        "openai",
    ]

    versions = {}

    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None

    return versions


def get_hardware_info() -> dict[str, Any]:
    """Collect PyTorch, CUDA, GPU and VRAM information."""

    info = {
        "cuda_available": False,
        "cuda_version": None,
        "gpu_name": None,
        "gpu_total_memory_gb": None,
    }

    try:
        import torch

        info["cuda_available"] = torch.cuda.is_available()
        info["cuda_version"] = torch.version.cuda

        if torch.cuda.is_available():
            device = torch.cuda.current_device()
            properties = torch.cuda.get_device_properties(device)

            info["gpu_name"] = properties.name
            info["gpu_total_memory_gb"] = round(
                properties.total_memory / (1024**3), 2
            )

    except ImportError:
        pass

    return info


def collect_reproducibility_info() -> dict[str, Any]:
    """Collect environment details required for experiment tracking."""

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version,
        "git": get_git_info(),
        "packages": get_package_versions(),
        "hardware": get_hardware_info(),
    }


def sha256_file(file_path: str | Path) -> str:
    """Calculate the SHA256 fingerprint of a file."""

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    hasher = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            hasher.update(chunk)

    return hasher.hexdigest()


def fingerprint_data(data: Any) -> str:
    """Generate a deterministic SHA256 fingerprint for JSON-compatible data."""

    serialized = json.dumps(
        data,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )

    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()



def set_seed(seed: int = 42, deterministic: bool = False) -> None:
    """Compatibility alias for the project's global reproducibility seed."""
    set_global_seed(seed=seed, deterministic=deterministic)
