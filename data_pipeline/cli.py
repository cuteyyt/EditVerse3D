"""Dispatch the ordinary-Python stages of the data pipeline."""

from __future__ import annotations

import runpy
import sys


COMMANDS = {
    "init-metadata": ("data_pipeline.metadata", "--init-only"),
    "merge-reports": ("data_pipeline.metadata", "--merge-only"),
    "render-trellis": ("data_pipeline.stages.render_trellis",),
    "validate-render": ("data_pipeline.stages.validate_render",),
    "voxelize": ("data_pipeline.stages.voxelize",),
    "extract-dino": ("data_pipeline.stages.extract_dino",),
    "encode-ss": ("data_pipeline.stages.encode_ss",),
    "encode-slat": ("data_pipeline.stages.encode_slat",),
}


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] in {"-h", "--help"}:
        commands = "\n  ".join(sorted(COMMANDS))
        print(f"usage: python -m data_pipeline <command> [args]\n\ncommands:\n  {commands}")
        return
    command = sys.argv.pop(1)
    try:
        module, *injected_args = COMMANDS[command]
    except KeyError as exc:
        raise SystemExit(f"unknown data-pipeline command: {command}") from exc
    sys.argv[1:1] = injected_args
    runpy.run_module(module, run_name="__main__")
