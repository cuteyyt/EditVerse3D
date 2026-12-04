"""Single-object CLI; run from the EditVerse3D repository root."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from demo.inputs import (LOG_ROOT, add_model_arguments,
                         pipeline_kwargs, prepared_dir, read_json, validate_case)
from trellis.utils.backend import configure_backend


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--case-dir", type=Path, help="prepared <uid>_<timestamp> case directory")
    mode.add_argument("--export-run", type=Path, help="export GLB from existing demo latents without resampling")
    mode.add_argument("--preview-run", type=Path, help="render existing demo latents without resampling")
    parser.add_argument("--case-root", type=Path, help="new case directory root; defaults to the input case's parent")
    parser.add_argument("--output-root", type=Path, default=LOG_ROOT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bbox", type=Path, help="override bbox JSON; use the prepared frame")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--no-preview", action="store_true")
    parser.add_argument("--preview-frames", type=int, default=300)
    parser.add_argument("--export-glb", action="store_true")
    parser.add_argument("--texture-size", type=int, default=1024, choices=[1024, 2048, 4096])
    add_model_arguments(parser)
    args = parser.parse_args()
    if not 0 <= args.seed < 2 ** 32 or args.preview_frames < 1:
        parser.error("seed must be in [0,2**32), and preview frames must be positive")
    if args.export_run:
        from demo.run import export_existing
        print(export_existing(args.export_run, args.texture_size))
        return
    if args.preview_run:
        from demo.run import preview_existing
        print(json.dumps(preview_existing(args.preview_run, args.preview_frames), indent=2))
        return
    prepared = prepared_dir(args.case_dir)
    bbox = read_json(args.bbox) if args.bbox else None
    inputs = validate_case(args.case_dir, prepared, bbox, args.reference)
    configure_backend()
    from trellis.pipelines.editverse3d import EditVerse3DPipeline
    from demo.run import execute, start_case

    pipeline = EditVerse3DPipeline(**pipeline_kwargs(args))
    inputs, output = start_case(inputs, args.case_root or args.case_dir.resolve().parent,
                                args.output_root, args.seed, pipeline.settings())
    products = execute(pipeline, inputs, output, seed=args.seed,
                       with_preview=not args.no_preview, frames=args.preview_frames,
                       with_glb=args.export_glb, texture_size=args.texture_size)
    print(json.dumps({"case_dir": str(inputs["case_dir"]), "output_dir": str(output), **products}, indent=2))


if __name__ == "__main__":
    main()
