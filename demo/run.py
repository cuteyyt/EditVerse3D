"""Execute validated requests shared by the CLI and UI."""

from pathlib import Path

import numpy as np

from demo.inputs import (PREPARED_FILES, case_uid, new_case,
                         model_box, read_json, write_json)
from trellis.utils.backend import configure_backend


def completed_request(output):
    """Read a completed inference request."""
    output = Path(output)
    if not all((output / name).is_file() for name in
               ("request.json", "ss_latent.npz", "slat_latent.npz")):
        return None
    request = read_json(output / "request.json")
    if request.get("inference_complete"):
        return request
    return None


def same_reference(first, second):
    """Compare image pixels because Gradio may copy an unchanged upload."""
    from PIL import Image

    with Image.open(first) as image:
        first_pixels = np.asarray(image.convert("RGBA"))
    with Image.open(second) as image:
        second_pixels = np.asarray(image.convert("RGBA"))
    return np.array_equal(first_pixels, second_pixels)


def matches_request(inputs, request, seed, settings):
    return (request["seed"] == seed
            and all(request.get(key) == value for key, value in settings.items())
            and np.allclose(inputs["model_bbox"], request["model_bbox"], rtol=0, atol=1e-8)
            and same_reference(inputs["reference"], request["reference"]))


def start_case(inputs, case_root, output_root, seed=42, settings=None):
    """Reuse a matching case or snapshot changed inputs under a fresh name."""
    from demo.prepare import copy_file, _save_reference

    case_root, output_root = Path(case_root).resolve(), Path(output_root).resolve()
    if case_root == output_root:
        raise ValueError("case-root and output-root must be different directories")
    original = inputs["case_dir"]
    previous_output = output_root / original.name
    settings = settings or {}
    local_case = (original.parent == case_root and case_uid(original) != original.name
                  and inputs["prepared"] == original / "prepared")
    unchanged = False
    if local_case:
        saved_box = model_box(read_json(original / "bbox.json"), inputs["normalization"])
        unchanged = (np.allclose(inputs["model_bbox"], saved_box, rtol=0, atol=1e-8)
                     and same_reference(inputs["reference"], original / "reference.png"))
    previous = completed_request(previous_output)
    if local_case and unchanged and previous and matches_request(inputs, previous, seed, settings):
        return inputs, previous_output
    case = original
    if not local_case or not unchanged or previous_output.exists():
        case = new_case(case_uid(original), case_root)
    output = output_root / case.name
    output.mkdir(parents=True, exist_ok=False)
    try:
        if case != original:
            copy_file(original / "source.glb", case / "source.glb")
            _save_reference(inputs["reference"], case / "reference.png")
            write_json(case / "bbox.json", inputs["bbox"])
            for name in (*PREPARED_FILES[1:], PREPARED_FILES[0]):
                copy_file(inputs["prepared"] / name, case / "prepared" / name)
    except Exception as exc:
        write_json(output / "error.json", {"error": type(exc).__name__, "message": str(exc)})
        raise
    return {**inputs, "case_dir": case, "prepared": case / "prepared",
            "reference": case / "reference.png"}, output


def execute(pipeline, inputs, output_dir, seed=42,
            with_preview=True, frames=300, fps=30, with_glb=False, texture_size=1024, progress=print):
    if not 0 <= seed < 2 ** 32:
        raise ValueError("seed must be in [0, 2**32)")
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    settings = pipeline.settings()
    request = completed_request(output_dir)
    if request is not None and not matches_request(inputs, request, seed, settings):
        raise FileExistsError(f"saved result has different editing inputs: {output_dir}")
    if request is None and any(output_dir.iterdir()):
        raise FileExistsError(f"use a fresh run directory: {output_dir}")
    products = {"ss_latent": str(output_dir / "ss_latent.npz"),
                "slat_latent": str(output_dir / "slat_latent.npz")}
    try:
        progress(f"Output directory: {output_dir}")
        if request is None:
            request = {"case_dir": str(inputs["case_dir"]), "prepared": str(inputs["prepared"]),
                       "reference": str(inputs["reference"]), "bbox": inputs["bbox"],
                       "model_bbox": inputs["model_bbox"].tolist(), "seed": seed,
                       "normalization": inputs["normalization"], "inference_complete": False, **settings}
            write_json(output_dir / "request.json", request)
            performance = pipeline.run(inputs["source"], inputs["model_bbox"], inputs["reference"],
                                       output_dir, seed, progress)
            request["inference_complete"] = True
            if performance is not None:
                request["inference_performance"] = performance
            write_json(output_dir / "request.json", request)
        else:
            progress("Reusing saved inference results")
        if with_preview:
            progress("Preparing turntable preview")
            products.update(preview_existing(output_dir, frames=frames, fps=fps, progress=progress))
        if with_glb:
            products["glb"] = export_existing(output_dir, texture_size, progress)
        return products
    except Exception as exc:
        write_json(output_dir / "error.json", {"error": type(exc).__name__, "message": str(exc)})
        raise


def export_existing(output_dir, texture_size=1024, progress=print):
    from trellis.utils.demo_export import GLB_MESH_SETTINGS, export_glb

    output_dir = Path(output_dir).resolve()
    if not (output_dir / "slat_latent.npz").is_file():
        raise FileNotFoundError(output_dir / "slat_latent.npz")
    request = read_json(output_dir / "request.json")
    if ((output_dir / "edited.glb").exists() and request.get("glb_texture_size") == texture_size
            and request.get("glb_mesh_settings") == GLB_MESH_SETTINGS):
        progress("Reusing textured GLB")
        return str(output_dir / "edited.glb")
    configure_backend()
    np.random.seed(request["seed"])
    result = export_glb(output_dir, request["normalization"], texture_size, progress)
    request["glb_texture_size"] = texture_size
    request["glb_mesh_settings"] = GLB_MESH_SETTINGS
    write_json(output_dir / "request.json", request)
    return result


def preview_existing(output_dir, frames=300, fps=30, progress=print):
    configure_backend()
    from trellis.utils.demo_export import preview

    output_dir = Path(output_dir).resolve()
    request = read_json(output_dir / "request.json")
    if ((output_dir / "preview.mp4").exists()
            and request.get("preview_frames") == frames and request.get("preview_fps") == fps):
        return {"preview": str(output_dir / "preview.mp4")}
    result = preview(output_dir, frames=frames, fps=fps, progress=progress)
    request["preview_frames"] = frames
    request["preview_fps"] = fps
    write_json(output_dir / "request.json", request)
    return result
