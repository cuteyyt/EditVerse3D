"""Demo paths, coordinate transforms, and CPU-only input validation."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path

import numpy as np

from data_pipeline.single_object import load_source, transform_box


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data" / "editverse3d" / "demo"
LOG_ROOT = REPO_ROOT / "logs" / "editverse3d" / "demo"
EXAMPLES_ROOT = REPO_ROOT / "assets" / "examples"
PREPARED_FILES = ("normalization.json", "ss_latent.npz", "slat_latent.npz")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def box(value):
    bounds = np.asarray([value["min"], value["max"]], dtype=np.float64)
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all():
        raise ValueError("bbox min/max must each contain three finite numbers")
    if (bounds[1] < bounds[0]).any() or not (bounds[1] > bounds[0]).any():
        raise ValueError("bbox max must be >= min on every axis, with a nonempty extent")
    if value.get("space", "source") not in {"source", "model"}:
        raise ValueError("bbox space must be 'source' or 'model'")
    return bounds


def model_box(value, normalization):
    bounds = box(value)
    if value.get("space", "source") == "source":
        bounds = transform_box(bounds, normalization["source_to_model"])
    if (bounds < -0.5 - 1e-6).any() or (bounds > 0.5 + 1e-6).any():
        raise ValueError("edit box is outside the prepared model frame; prepare the source again with this box")
    return np.clip(bounds, -0.5, 0.5)


def prepared_dir(case_dir):
    return Path(case_dir).resolve() / "prepared"


def case_uid(case_dir):
    return re.sub(r"_\d{8}_\d{6}_\d{6}$", "", Path(case_dir).name)


def new_case(uid, case_root=DATA_ROOT):
    uid = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", str(uid)).strip(" .")
    if not uid:
        raise ValueError("the source mesh needs a nonempty filename")
    path = Path(case_root).resolve() / f"{uid}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def prepared_cases(case_root):
    root = Path(case_root).resolve()
    if not root.is_dir():
        return []
    return sorted(case.name for case in root.iterdir()
                  if case.is_dir() and not case.is_symlink()
                  and all((case / name).is_file() for name in ("source.glb", "reference.png", "bbox.json"))
                  and all((case / "prepared" / name).is_file() for name in PREPARED_FILES))


def validate_input_files(case_dir, bbox=None, reference=None):
    from PIL import Image

    case_dir = Path(case_dir).resolve()
    source = case_dir / "source.glb"
    if not source.is_file():
        raise FileNotFoundError(source)
    bbox = bbox if bbox is not None else read_json(case_dir / "bbox.json")
    box(bbox)
    reference = Path(reference) if reference is not None else case_dir / "reference.png"
    with Image.open(reference) as image:
        rgba = image.convert("RGBA")
        if not np.asarray(rgba.getchannel("A")).any():
            raise ValueError("reference image has no foreground")
    return bbox, reference.resolve()


def validate_case(case_dir, prepared, bbox=None, reference=None):
    case_dir, prepared = Path(case_dir).resolve(), Path(prepared).resolve()
    bbox, reference = validate_input_files(case_dir, bbox, reference)
    normalization = read_json(prepared / "normalization.json")
    transform = np.asarray(normalization["source_to_model"], dtype=np.float64)
    if (transform.shape != (4, 4) or not np.isfinite(transform).all()
            or not np.allclose(transform[3], [0, 0, 0, 1])
            or np.linalg.matrix_rank(transform[:3, :3]) != 3):
        raise ValueError("invalid source-to-model transform")
    bounds = model_box(bbox, normalization)
    ss, feats, coords = load_source(prepared)
    return {"case_dir": case_dir, "prepared": prepared, "reference": reference.resolve(),
            "bbox": bbox, "model_bbox": bounds, "normalization": normalization,
            "source": (ss, feats, coords)}


def add_model_arguments(parser):
    parser.add_argument("--ss-config", type=Path, default=REPO_ROOT / "trellis/configs/generation/editverse3d_ss_fixed_gb96_s20k.json")
    parser.add_argument("--slat-config", type=Path, default=REPO_ROOT / "trellis/configs/generation/editverse3d_slat_fixed_gb96_s12p5k.json")
    parser.add_argument("--ss-run", type=Path, default=REPO_ROOT / "logs/editverse3d/editverse3d_ss_fixed_gb96_s20k")
    parser.add_argument("--slat-run", type=Path, default=REPO_ROOT / "logs/editverse3d/editverse3d_slat_fixed_gb96_s12p5k")
    parser.add_argument("--ss-step", type=int, default=20000)
    parser.add_argument("--slat-step", type=int, default=12500)
    parser.add_argument("--ema", action="store_true", help="use EMA 0.9999 for both stages; default: non-EMA")


def pipeline_kwargs(args):
    return {key: getattr(args, key) for key in
            ("ss_config", "slat_config", "ss_run", "slat_run", "ss_step", "slat_step", "ema")}
