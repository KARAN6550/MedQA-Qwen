"""Adapter checkpoint saving, verification, and reloading utilities."""

import hashlib
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch


class CheckpointError(RuntimeError):
    """Raised when checkpoint operations fail."""


def _sha256_file(path: Path) -> str:
    """Calculate SHA256 for a file."""

    hasher = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            hasher.update(chunk)

    return hasher.hexdigest()


def _write_json(path: Path, data: dict[str, Any]) -> None:
    """Write JSON metadata."""

    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, sort_keys=True, default=str)
        file.flush()
        os.fsync(file.fileno())


def create_checkpoint_manifest(
    checkpoint_dir: str | Path,
) -> dict[str, str]:
    """Generate SHA256 fingerprints for checkpoint files."""

    checkpoint_dir = Path(checkpoint_dir)

    manifest = {}

    for path in sorted(checkpoint_dir.rglob("*")):
        if not path.is_file() or path.name == "artifact_manifest.json":
            continue

        relative_path = str(path.relative_to(checkpoint_dir))
        manifest[relative_path] = _sha256_file(path)

    return manifest


def save_adapter_checkpoint(
    model: Any,
    processor: Any,
    output_dir: str | Path,
    config: dict[str, Any],
    metadata: dict[str, Any] | None = None,
    overwrite: bool = False,
) -> Path:
    """Save a PEFT adapter and metadata into a checkpoint directory."""

    output_dir = Path(output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    if output_dir.exists() and not overwrite:
        raise CheckpointError(
            f"Checkpoint already exists: {output_dir}"
        )

    if not hasattr(model, "save_pretrained"):
        raise CheckpointError(
            "Model does not support save_pretrained()."
        )

    if not getattr(model, "peft_config", None):
        raise CheckpointError(
            "Expected a PEFT model with an attached adapter."
        )

    if not hasattr(processor, "save_pretrained"):
        raise CheckpointError(
            "Processor does not support save_pretrained()."
        )

    staging_dir = Path(
        tempfile.mkdtemp(
            prefix=f".{output_dir.name}.tmp-",
            dir=output_dir.parent,
        )
    )

    backup_dir = None

    try:
        print("Saving PEFT adapter...")

        model.save_pretrained(
            staging_dir,
            safe_serialization=True,
        )

        processor.save_pretrained(
            staging_dir / "processor"
        )

        checkpoint_metadata = {
            "format_version": "1.0",
            "checkpoint_type": "peft_adapter",
            "created_at_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            "pytorch_version": torch.__version__,
            **(metadata or {}),
        }

        _write_json(
            staging_dir / "resolved_config.json",
            config,
        )

        _write_json(
            staging_dir / "checkpoint_metadata.json",
            checkpoint_metadata,
        )

        manifest = create_checkpoint_manifest(staging_dir)

        _write_json(
            staging_dir / "artifact_manifest.json",
            manifest,
        )

        if output_dir.exists():
            backup_dir = output_dir.with_name(
                output_dir.name + ".backup"
            )

            if backup_dir.exists():
                shutil.rmtree(backup_dir)

            os.replace(output_dir, backup_dir)

        os.replace(staging_dir, output_dir)

        if backup_dir and backup_dir.exists():
            shutil.rmtree(backup_dir)

        print(f"Checkpoint saved: {output_dir}")

        verify_checkpoint(output_dir)

        return output_dir

    except Exception as exc:
        if staging_dir.exists():
            shutil.rmtree(staging_dir)

        if backup_dir and backup_dir.exists():
            if output_dir.exists():
                shutil.rmtree(output_dir)

            os.replace(backup_dir, output_dir)

        raise CheckpointError(
            f"Checkpoint saving failed: {exc}"
        ) from exc


def verify_checkpoint(
    checkpoint_dir: str | Path,
) -> bool:
    """Verify adapter files and checkpoint artifact fingerprints."""

    checkpoint_dir = Path(checkpoint_dir)

    if not checkpoint_dir.is_dir():
        raise CheckpointError(
            f"Checkpoint directory does not exist: {checkpoint_dir}"
        )

    required_files = [
        checkpoint_dir / "adapter_config.json",
        checkpoint_dir / "checkpoint_metadata.json",
        checkpoint_dir / "resolved_config.json",
        checkpoint_dir / "artifact_manifest.json",
    ]

    for path in required_files:
        if not path.is_file():
            raise CheckpointError(
                f"Missing checkpoint file: {path.name}"
            )

    adapter_files = [
        checkpoint_dir / "adapter_model.safetensors",
        checkpoint_dir / "adapter_model.bin",
    ]

    if not any(path.is_file() for path in adapter_files):
        raise CheckpointError("Adapter weight file is missing.")

    processor_dir = checkpoint_dir / "processor"

    if not processor_dir.is_dir():
        raise CheckpointError("Processor directory is missing.")

    with (checkpoint_dir / "artifact_manifest.json").open(
        "r",
        encoding="utf-8",
    ) as file:
        manifest = json.load(file)

    if not isinstance(manifest, dict) or not manifest:
        raise CheckpointError("Invalid or empty artifact manifest.")

    for relative_path, expected_hash in manifest.items():
        path = checkpoint_dir / relative_path

        if not path.is_file():
            raise CheckpointError(
                f"Manifest artifact missing: {relative_path}"
            )

        actual_hash = _sha256_file(path)

        if actual_hash != expected_hash:
            raise CheckpointError(
                f"SHA256 mismatch: {relative_path}"
            )

    print("Checkpoint integrity verification successful.")

    return True


def load_adapter_checkpoint(
    base_model: Any,
    checkpoint_dir: str | Path,
    is_trainable: bool = False,
) -> Any:
    """Reload a saved PEFT adapter onto its compatible base model."""

    from peft import PeftModel

    checkpoint_dir = Path(checkpoint_dir)

    verify_checkpoint(checkpoint_dir)

    try:
        model = PeftModel.from_pretrained(
            base_model,
            str(checkpoint_dir),
            is_trainable=is_trainable,
        )
    except Exception as exc:
        raise CheckpointError(
            f"Could not reload PEFT adapter: {exc}"
        ) from exc

    print("PEFT adapter reloaded successfully.")

    return model
