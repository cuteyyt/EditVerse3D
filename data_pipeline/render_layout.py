"""On-disk records shared by the dataset stages and Blender."""

import json
import math
import os
from pathlib import Path
from uuid import uuid4

from data_pipeline.datasets import BRANCHES, SUPPORTED_DATASETS
from data_pipeline.paths import DatasetPaths


def dataset_render(folder):
    folder = Path(os.path.abspath(folder))
    branch = folder.parent.parent.parent
    return (folder.parent.parent.name == "renders" and folder.parent.name in {"24", "24norm", "150", "150norm"}
            and branch.name in BRANCHES and branch.parent.name in SUPPORTED_DATASETS)


def render_mesh_path(folder):
    if folder.parent.name in {"150", "150norm"} and dataset_render(folder):
        return folder.parent.parent.parent / "trellis" / ("renders" + folder.parent.name) / "meshes" / (folder.name + ".ply")
    return folder / "mesh.ply"


def normalization_path(folder):
    if dataset_render(folder):
        return folder.parent.parent.parent / "normalization" / (folder.name + ".json")
    return folder / "normalization_factors.json"


def grouped_factors(path):
    path = Path(os.path.abspath(path))
    return path.parent.name == "normalization" and path.parent.parent.name in BRANCHES


def read_factors(path, group="self", *, missing_ok=False):
    try:
        record = json.loads(path.read_bytes())
    except FileNotFoundError:
        if missing_ok:
            return None
        raise
    if grouped_factors(path) and group not in record and missing_ok:
        return None
    factors = record[group] if grouped_factors(path) else record
    scale, offset = factors["scale"], factors["offset"]
    if (type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0
            or not isinstance(offset, list) or len(offset) != 3
            or not all(type(x) in (int, float) and math.isfinite(x) for x in offset)):
        raise ValueError(f"Invalid normalization: {path}")
    return factors


def write_factors(path, factors, group="self"):
    grouped = grouped_factors(path)
    existing = grouped and path.is_file()
    record = json.loads(path.read_bytes()) if existing else {}
    if group in record:
        if record[group] != factors:
            raise ValueError(f"Conflicting {group} normalization: {path}")
        return
    record[group] = factors
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temp.write_text(json.dumps(record if grouped else factors, indent=4, allow_nan=False) + "\n", encoding="utf-8")
        if grouped and not existing:
            # The 24- and 150-view jobs may normalize the same object concurrently.
            try:
                if os.name == "nt":
                    temp.rename(path)
                else:
                    os.link(temp, path)
            except FileExistsError:
                write_factors(path, factors, group)
        else:
            temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def prepare_joint_factors(folder):
    path = normalization_path(folder)
    if read_factors(path, "joint", missing_ok=True) is None:
        uid, _ = folder.name.rsplit("_", 1)
        merged = DatasetPaths.from_branch(folder.parent.parent.parent).merged
        write_factors(path, read_factors(merged / "normalization" / (uid + ".json")), "joint")


def saved_frames(path, count):
    frames = json.loads(path.read_bytes())["frames"]
    if not isinstance(frames, list) or len(frames) != count:
        raise ValueError(f"Invalid camera count: {path}")
    for index, frame in enumerate(frames):
        pose = frame["transform_matrix"]
        if (frame["file_path"] != f"{index:03d}.png" or not 0 < frame["camera_angle_x"] < math.pi
                or len(pose) != 4 or any(len(row) != 4 for row in pose)
                or not all(math.isfinite(x) for row in pose for x in row)
                or pose[3] != [0, 0, 0, 1]):
            raise ValueError(f"Invalid camera in {path} at frame {index}")
    return frames
