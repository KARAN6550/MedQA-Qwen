"""Utilities for downloading and loading project datasets."""

import subprocess
from pathlib import Path
from typing import Any

from datasets import DatasetDict, load_dataset


def load_huggingface_dataset(
    dataset_id: str,
    config_name: str | None = None,
    revision: str | None = None,
    cache_dir: str | Path | None = None,
) -> DatasetDict:
    """Load a dataset from Hugging Face."""

    if not isinstance(dataset_id, str) or not dataset_id.strip():
        raise ValueError("dataset_id must be a non-empty string.")

    dataset = load_dataset(
        path=dataset_id,
        name=config_name,
        revision=revision,
        cache_dir=str(cache_dir) if cache_dir else None,
    )

    return dataset


def _run_git_command(
    command: list[str],
    cwd: Path | None = None,
) -> str:
    """Execute a Git command and return its output."""

    try:
        result = subprocess.run(
            command,
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
            timeout=600,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Git operation timed out.") from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"Git operation failed: {exc.stderr.strip()}"
        ) from exc

    return result.stdout.strip()


def clone_git_repository(
    repo_url: str,
    destination: str | Path,
    revision: str | None = None,
) -> dict[str, Any]:
    """Clone a Git repository or reuse an existing checkout."""

    if not isinstance(repo_url, str) or not repo_url.strip():
        raise ValueError("repo_url must be a non-empty string.")

    destination = Path(destination)

    if destination.exists():
        if not (destination / ".git").exists():
            raise ValueError(
                f"Destination exists but is not a Git repository: {destination}"
            )

        existing_url = _run_git_command(
            ["git", "remote", "get-url", "origin"],
            cwd=destination,
        )

        if existing_url.rstrip("/") != repo_url.rstrip("/"):
            raise ValueError("Existing repository has a different remote URL.")

        if revision:
            _run_git_command(
                ["git", "fetch", "--all", "--tags"],
                cwd=destination,
            )
            _run_git_command(
                ["git", "checkout", "--force", revision],
                cwd=destination,
            )

    else:
        destination.parent.mkdir(parents=True, exist_ok=True)

        _run_git_command(
            ["git", "clone", repo_url, str(destination)]
        )

        if revision:
            _run_git_command(
                ["git", "checkout", "--force", revision],
                cwd=destination,
            )

    commit_sha = _run_git_command(
        ["git", "rev-parse", "HEAD"],
        cwd=destination,
    )

    return {
        "repository_url": repo_url,
        "local_path": str(destination.resolve()),
        "commit_sha": commit_sha,
    }


def get_git_revision(repository_path: str | Path) -> str:
    """Return the current Git commit SHA of a local repository."""

    repository_path = Path(repository_path)

    if not repository_path.is_dir():
        raise FileNotFoundError(
            f"Repository directory not found: {repository_path}"
        )

    return _run_git_command(
        ["git", "rev-parse", "HEAD"],
        cwd=repository_path,
    )
