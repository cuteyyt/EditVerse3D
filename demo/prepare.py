"""Create a source case and encode its GLB on a GPU worker."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from data_pipeline.single_object import prepare_source
from demo.inputs import (DATA_ROOT, box, case_uid, new_case, prepared_dir,
                         validate_input_files)


def copy_file(source, destination):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_name(f".{destination.name}.tmp.{os.getpid()}")
    try:
        shutil.copyfile(source, tmp)
        os.replace(tmp, destination)
    finally:
        tmp.unlink(missing_ok=True)


def initialize_case(input_dir, case_dir):
    """Copy initial inputs into a writable case, preserving existing case files."""
    input_dir, case_dir = Path(input_dir).resolve(), Path(case_dir).resolve()
    validate_input_files(input_dir)
    case_dir.mkdir(parents=True, exist_ok=True)
    for name in ("source.glb", "reference.png", "bbox.json"):
        destination = case_dir / name
        if not destination.exists():
            copy_file(input_dir / name, destination)
    validate_input_files(case_dir)
    return case_dir


def _save_reference(source, destination):
    destination = Path(destination)
    with Image.open(source) as image:
        rgba = image.convert("RGBA")
        if not np.asarray(rgba.getchannel("A")).any():
            raise ValueError("reference image has no foreground")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp.{os.getpid()}")
    try:
        rgba.save(temporary, format="PNG")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def prepare_mesh(case_dir, blender_path, batch_size=1, progress=print):
    """Prepare the source in the joint frame defined by its GLB and coarse box."""
    case_dir = Path(case_dir).resolve()
    requested, _ = validate_input_files(case_dir)
    if requested.get("space", "source") != "source":
        raise ValueError("prepare a raw GLB using a box in its source coordinate system")
    return prepare_source(case_dir / "source.glb", prepared_dir(case_dir), box(requested),
                          blender_path, batch_size, progress)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    mesh = sub.add_parser("mesh", help="render and encode a raw GLB on one GPU")
    source = mesh.add_mutually_exclusive_group(required=True)
    source.add_argument("--input-dir", type=Path, help="initial source.glb, reference.png and bbox.json directory")
    source.add_argument("--example", help="bundled example UID")
    mesh.add_argument("--case-root", type=Path, default=DATA_ROOT,
                      help="destination root for new <uid>_<timestamp> cases")
    mesh.add_argument("--blender", type=Path, required=True,
                      help="path to the Blender 3.0.1 executable")
    mesh.add_argument("--feature-batch-size", type=int, default=1)
    args = parser.parse_args()
    if args.example:
        from demo.examples import load_examples

        examples = {example.uid: example for example in load_examples()}
        if args.example not in examples:
            parser.error(f"unknown example UID: {args.example}")
        args.input_dir = examples[args.example].input_dir
    validate_input_files(args.input_dir)
    case = new_case(case_uid(args.input_dir), args.case_root)
    initialize_case(args.input_dir, case)
    prepared = prepare_mesh(case, args.blender, args.feature_batch_size)
    print(json.dumps({"case_dir": str(case), "prepared": str(prepared)}))


if __name__ == "__main__":
    main()
