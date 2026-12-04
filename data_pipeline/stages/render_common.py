"""Shared structural completion checks for Blender render producers."""

from __future__ import annotations

import json
import os
import platform
import subprocess
from pathlib import Path

from data_pipeline.render_layout import (
    normalization_path, read_factors, render_mesh_path, saved_frames, dataset_render,
)

def get_gpu_ids() -> list[str]:
    """Return device identifiers within the caller's CUDA visibility selection."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        devices = []
        for device in visible.split(","):
            device = device.strip()
            if not device or device == "-1":
                break
            devices.append(device)
        if not devices:
            raise RuntimeError("CUDA_VISIBLE_DEVICES disables GPU rendering")
        return devices
    if platform.system() == "Windows":
        return ["0"]
    try:
        result = subprocess.check_output(
            ["nvidia-smi", "-L"], stderr=subprocess.STDOUT, timeout=15
        )
        devices = [
            line.split(":", 1)[0].removeprefix("GPU ").strip()
            for line in result.decode().splitlines() if line.startswith("GPU ")
        ]
        if not devices:
            raise RuntimeError("nvidia-smi reported no GPUs")
        return devices
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"Warning: Could not detect GPUs. Defaulting to GPU 0. Error: {exc}")
        return ["0"]


def _load_json(path: Path):
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"missing or empty JSON: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def render_complete(
    folder: Path,
    num_views: int,
    joint_norm: bool,
    *,
    require_mesh: bool = False,
) -> bool:
    if not folder.is_dir():
        return False
    normalization = folder / "normalization_factors.json"
    if joint_norm and normalization.exists():
        raise RuntimeError(
            "normalization_factors.json unexpectedly present in joint-norm folder"
        )
    try:
        if dataset_render(folder):
            read_factors(normalization_path(folder), "joint" if joint_norm else "self")
            frames = saved_frames(folder / "transforms.json", num_views)
        else:
            if not joint_norm and not isinstance(_load_json(normalization), dict):
                return False
            transforms = _load_json(folder / "transforms.json")
            frames = transforms.get("frames") if isinstance(transforms, dict) else None
            views = _load_json(folder / "views.json")
            if not isinstance(views, list) or len(views) != num_views:
                return False
        expected_pngs = {f"{index:03d}.png" for index in range(num_views)}
        if not isinstance(frames, list) or len(frames) != num_views:
            return False
        frame_paths = {
            str(frame.get("file_path")) for frame in frames if isinstance(frame, dict)
        }
        if frame_paths != expected_pngs:
            return False
        actual_pngs = {path.name for path in folder.glob("*.png") if path.is_file()}
        if actual_pngs != expected_pngs:
            return False
        if any((folder / name).stat().st_size == 0 for name in expected_pngs):
            return False
        if require_mesh:
            mesh = render_mesh_path(folder)
            if not mesh.is_file() or mesh.stat().st_size == 0:
                return False
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return True
