"""Resolve upstream TRELLIS files from Hugging Face or a local model folder."""

from __future__ import annotations

import json
import os
from pathlib import Path


TRELLIS_MODEL_ID = "microsoft/TRELLIS-image-large"
TRELLIS_CKPT_ROOT = f"{TRELLIS_MODEL_ID}/ckpts"


def resolve_reference(reference: str | os.PathLike) -> str:
    """Redirect upstream model references when a local model folder is configured."""
    reference = os.fspath(reference)
    normalized = reference.replace("\\", "/")
    prefix = f"{TRELLIS_MODEL_ID}/"
    local_root = os.environ.get("EDITVERSE3D_TRELLIS_MODEL")
    if normalized.startswith(prefix):
        if local_root:
            root = Path(local_root).expanduser().resolve()
            return str(root / normalized[len(prefix):])
        return normalized
    return reference


def pretrained_file(reference: str | os.PathLike, suffix: str = "") -> str:
    """Resolve a local file or an owner/repository/file Hugging Face reference."""
    reference = resolve_reference(reference)
    if suffix and not reference.endswith(suffix):
        reference += suffix
    local_path = Path(reference).expanduser()
    if local_path.is_file():
        return str(local_path)
    if local_path.is_absolute() or reference.startswith((".", "~")):
        raise FileNotFoundError(f"pretrained file not found: {local_path}")
    parts = reference.replace("\\", "/").split("/")
    if len(parts) < 3 or any(not part or part in {".", ".."} for part in parts):
        raise ValueError(
            "expected a local checkpoint path or owner/repository/file reference, "
            f"got {reference!r}"
        )
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id="/".join(parts[:2]), filename="/".join(parts[2:]))


def load_pipeline_config(model_root: str | os.PathLike = TRELLIS_MODEL_ID) -> dict:
    root = os.fspath(model_root).rstrip("/\\")
    path = pretrained_file(f"{root}/pipeline.json")
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)
