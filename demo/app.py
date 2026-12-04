"""Local web UI; GPU execution stays on the machine running this process."""

from __future__ import annotations

import argparse
import os
from datetime import datetime
from pathlib import Path

import numpy as np

from data_pipeline.single_object import mesh_bounds, transform_box
from demo.inputs import (DATA_ROOT, EXAMPLES_ROOT, LOG_ROOT, PREPARED_FILES, add_model_arguments,
                         box, case_uid, model_box, new_case,
                         pipeline_kwargs, prepared_cases, prepared_dir, read_json,
                         validate_case, write_json)
from demo.progress import status_html, stream_operation
from demo.viewer import MODEL_VIEW_OPTIONS, model_viewer
from trellis.utils.backend import configure_backend


NEW_SOURCE = "New case"
REUSE_SOURCE = "Open case"


REFERENCE_IMAGE_HEAD = """<script>
(() => {
    const guard = (event) => {
        if (!(event.target instanceof Element) ||
            !event.target.closest("#reference-image")) return;
        if ((event.type === "dragstart" && event.target.tagName === "IMG") ||
            (event.type === "drop" && !event.dataTransfer?.files.length)) {
            event.preventDefault();
            event.stopPropagation();
        } else if (event.type === "drop") {
            // Gradio reads files after a DOM update, when the native transfer is protected.
            const transfer = new DataTransfer();
            for (const file of event.dataTransfer.files) transfer.items.add(file);
            Object.defineProperty(event, "dataTransfer", {value: transfer});
        }
    };
    document.addEventListener("dragstart", guard, true);
    document.addEventListener("drop", guard, true);
})();
</script>"""


UI_CSS = """
.glb-viewer,
.glb-viewer .html-container {
    padding: 0 !important;
}
#source-panel {
    position: relative;
    height: 400px;
    min-height: 400px;
    overflow: hidden;
}
#source-panel > .form {
    padding: 0;
    border: 0;
    gap: 0;
}
#source-view-slot {
    border: 0;
    padding: 0;
}
#source-panel #source-upload,
#source-panel .glb-viewer {
    border: 0 !important;
    border-radius: 0;
    box-shadow: none;
}
#replace-source {
    position: absolute;
    z-index: 3;
    top: 6px;
    right: 76px;
    width: auto;
    min-width: 0;
    min-height: 28px;
    padding: 3px 9px;
    font-size: 12px;
}
#example-gallery,
#example-gallery .gallery-container,
#example-gallery .grid-wrap {
    height: auto !important;
    min-height: 0 !important;
    max-height: none !important;
    overflow-y: visible;
}
#example-gallery .grid-container {
    grid-auto-rows: 140px;
}
#example-gallery .thumbnail-item {
    aspect-ratio: auto;
}
#run-controls,
#export-controls {
    align-items: flex-end;
}
#run-controls .form,
#run-controls .block,
#export-controls .form,
#export-controls .block {
    border: none;
    padding: 0;
    background: transparent;
    box-shadow: none;
}
#run-controls .wrap-inner,
#export-controls .wrap-inner {
    min-height: 46px;
    box-sizing: border-box;
    align-items: center;
}
#run-controls button,
#export-controls button {
    min-height: 48px;
}
#run-controls input[type="number"] {
    height: 48px;
    box-sizing: border-box;
}
#edit-status .compact-status {
    min-height: 56px;
    padding: 8px 0;
}
#edit-status .status-meta {
    font-size: 0.85em;
    opacity: 0.75;
    margin-top: 4px;
}
#edit-status .status-track {
    height: 5px;
    overflow: hidden;
    border-radius: 4px;
    background: var(--border-color-primary);
    margin-top: 8px;
}
#edit-status .status-track > div {
    height: 100%;
    background: var(--color-accent);
}
#edit-status .status-indeterminate > div {
    width: 25%;
    animation: edit-progress 1s linear infinite;
}
@keyframes edit-progress {
    from { transform: translateX(-100%); }
    to { transform: translateX(400%); }
}
@media (max-width: 640px) {
    #run-controls > .form,
    #export-controls > .form,
    #export-controls > button {
        flex-basis: 100%;
    }
    #example-gallery .grid-container {
        grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
    }
}
"""


def log_ui(message):
    timestamp = datetime.now().astimezone().isoformat(timespec="milliseconds")
    print(f"[{timestamp}] [EditVerse3D UI] {message}", flush=True)


def build_app(args):
    output_root = args.output_root.resolve()
    case_root = args.case_root.resolve()
    os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
    import gradio as gr
    log_ui(f"Gradio {gr.__version__}")

    from demo.prepare import copy_file, prepare_mesh, _save_reference
    from demo.examples import load_examples
    from demo.run import completed_request, execute, export_existing, start_case

    examples = load_examples(args.examples_dir)
    pipeline_cache = [None]

    def region(values):
        if any(value is None or not str(value).strip() for value in values):
            raise gr.Error("Set all six edit-region coordinates first.")
        try:
            coordinates = [float(value) for value in values]
            requested = {"space": "source", "min": coordinates[:3], "max": coordinates[3:]}
            box(requested)
        except (TypeError, ValueError) as exc:
            raise gr.Error(f"Invalid edit region: {exc}") from exc
        return requested

    def viewer_region(view):
        if not view:
            raise gr.Error("Upload a source GLB first.")
        return region(np.asarray(view["bounds"]).flatten().tolist())

    def viewer_value(source, requested):
        return {"path": str(source), "bounds": [requested["min"], requested["max"]]}

    def ready(source, reference, current, requested):
        if not (source and reference and current):
            return False
        prepared = prepared_dir(current)
        if not all((prepared / name).is_file() for name in PREPARED_FILES):
            return False
        try:
            model_box(requested, read_json(prepared / "normalization.json"))
        except (OSError, ValueError, KeyError):
            return False
        return True

    def clear_results():
        return {current_run: None, glb_view: None, result_video: None, downloads: None,
                export_button: gr.update(interactive=False)}

    def result_files(output):
        names = ("ss_latent.npz", "slat_latent.npz", "preview.mp4", "edited.glb")
        return [str(Path(output) / name) for name in names if (Path(output) / name).is_file()]

    def saved_results(output):
        output = Path(output)
        return {current_run: str(output),
                glb_view: str(output / "edited.glb") if (output / "edited.glb").is_file() else None,
                result_video: str(output / "preview.mp4") if (output / "preview.mp4").is_file() else None,
                downloads: result_files(output), export_button: gr.update(interactive=True)}

    def reset_inputs(mode, message):
        creating = mode == NEW_SOURCE
        return {**clear_results(), current_case: None, source_uid: None,
                source: gr.update(value=None, visible=creating, interactive=creating),
                source_view: None, source_view_slot: gr.update(visible=not creating), reference: None,
                gallery: gr.update(selected_index=None, visible=creating),
                replace_source: gr.update(value=None, visible=False),
                **dict(zip(controls, [""] * 6)),
                apply_button: gr.update(interactive=False),
                prepare_button: gr.update(interactive=False), run_button: gr.update(interactive=False),
                status: status_html(message)}

    def mode_changed(mode):
        return {**reset_inputs(mode, "Choose an example or upload a GLB." if mode == NEW_SOURCE
                               else "Choose a case to open."),
                reuse_controls: gr.update(visible=mode == REUSE_SOURCE),
                reuse_choice: gr.update(choices=prepared_cases(case_root), value=None)}

    def refresh_prepared(mode, selected):
        choices = prepared_cases(case_root)
        if selected and selected not in choices:
            return {**reset_inputs(mode, "Choose a case to open."),
                    reuse_choice: gr.update(choices=choices, value=None)}
        return {reuse_choice: gr.update(choices=choices, value=selected)}

    def select_prepared(mode, selected):
        if mode != REUSE_SOURCE or not selected:
            return reset_inputs(mode, "Choose a case to open.")
        if selected not in prepared_cases(case_root):
            return {**reset_inputs(mode, "Prepared data is unavailable. Refresh the list."),
                    reuse_choice: gr.update(value=None)}
        case = case_root / selected
        try:
            inputs = validate_case(case, prepared_dir(case))
        except (OSError, ValueError, KeyError) as exc:
            return {**reset_inputs(mode, f"Unable to load prepared data: {exc}"),
                    reuse_choice: gr.update(value=None)}
        bounds = box(inputs["bbox"])
        if inputs["bbox"].get("space", "source") == "model":
            bounds = transform_box(bounds, np.linalg.inv(inputs["normalization"]["source_to_model"]))
        requested = {"space": "source", "min": bounds[0].tolist(), "max": bounds[1].tolist()}
        output = output_root / case.name
        request = completed_request(output)
        results = saved_results(output) if request else clear_results()
        return {**results, current_case: str(case), source_uid: case_uid(case),
                source: gr.update(value=str(case / "source.glb"), visible=False, interactive=False),
                source_view: viewer_value(case / "source.glb", requested),
                source_view_slot: gr.update(visible=True),
                reference: str(case / "reference.png"), **dict(zip(controls, bounds.flatten().tolist())),
                seed: request["seed"] if request else 42,
                texture: request.get("glb_texture_size", 1024) if request else 1024,
                replace_source: gr.update(visible=True), apply_button: gr.update(interactive=True),
                prepare_button: gr.update(interactive=False), run_button: gr.update(interactive=True),
                status: status_html(f"Opened {selected}. " + (
                    "Saved results loaded." if request else "Source prepared. Click Run edit."))}

    def select_example(mode, event):
        if mode != NEW_SOURCE:
            raise gr.Error("Select New case to load an example.")
        if type(event.index) is not int or not 0 <= event.index < len(examples):
            raise gr.Error("Choose an example from the gallery.")
        example = examples[event.index]
        values = example.bounds.flatten().tolist()
        source_path = str(example.input_dir / "source.glb")
        reference_path = str(example.input_dir / "reference.png")
        preview = viewer_value(source_path, region(values))
        return {**clear_results(), current_case: None, source_uid: example.uid,
                source: gr.update(value=source_path, visible=False, interactive=True),
                source_view: preview, source_view_slot: gr.update(visible=True),
                reference: reference_path, seed: example.seed,
                replace_source: gr.update(visible=True),
                **dict(zip(controls, values)),
                apply_button: gr.update(interactive=True),
                prepare_button: gr.update(interactive=True),
                run_button: gr.update(interactive=False),
                status: status_html(f"{example.label} loaded. Click Prepare source.")}

    # Gradio is imported after analytics configuration.
    select_example.__annotations__["event"] = gr.SelectData

    def uploaded(uploaded_file):
        values = [""] * 6
        if uploaded_file:
            bounds = mesh_bounds(uploaded_file)
            center, extent = bounds.mean(0), (bounds[1] - bounds[0]) / 10
            values = [*(center - extent).tolist(), *(center + extent).tolist()]
        preview = viewer_value(uploaded_file, region(values)) if uploaded_file else None
        return {**clear_results(), current_case: None, input_mode: NEW_SOURCE,
                reuse_controls: gr.update(visible=False),
                reuse_choice: gr.update(value=None),
                source_uid: Path(uploaded_file).stem if uploaded_file else None,
                source: gr.update(value=uploaded_file, visible=not bool(uploaded_file), interactive=True),
                source_view: preview, source_view_slot: gr.update(visible=bool(uploaded_file)),
                replace_source: gr.update(value=None, visible=bool(uploaded_file)),
                **dict(zip(controls, values)),
                gallery: gr.update(selected_index=None, visible=True),
                apply_button: gr.update(interactive=bool(uploaded_file)),
                prepare_button: gr.update(interactive=bool(uploaded_file)),
                run_button: gr.update(interactive=False),
                status: status_html("Choose an edit region, then prepare the source." if uploaded_file else "Waiting for inputs")}

    def region_dragged(view, source, reference, current, event):
        requested = viewer_region(view)
        moving = event.phase == "start"
        enabled = not moving and ready(source, reference, current, requested)
        message = "Adjusting edit region…" if moving else (
            "Edit region updated. Click Run edit." if enabled
            else "Edit region updated. Prepare the source before running.")
        return {**clear_results(), **dict(zip(controls, [*requested["min"], *requested["max"]])),
                prepare_button: gr.update(interactive=bool(source and reference) and not moving and not enabled),
                run_button: gr.update(interactive=enabled), status: status_html(message)}

    region_dragged.__annotations__["event"] = gr.EventData

    def apply_coordinates(source, reference, current, *values):
        try:
            requested = region(values)
        except gr.Error:
            return {**clear_results(), prepare_button: gr.update(interactive=False),
                    run_button: gr.update(interactive=False),
                    status: status_html("Enter six valid edit-region coordinates.")}
        enabled = ready(source, reference, current, requested)
        return {**clear_results(), source_view: viewer_value(source, requested) if source else None,
                prepare_button: gr.update(interactive=bool(source and reference) and not enabled),
                run_button: gr.update(interactive=enabled),
                status: status_html("Coordinates applied. Click Run edit." if enabled
                    else "Coordinates applied. Prepare the source before running.")}

    def prepare_source(mode, uid, source_path, reference_path, current, view, progress):
        progress("Checking source inputs")
        if not source_path or not reference_path:
            raise gr.Error("Provide a source GLB and a reference image.")
        requested = viewer_region(view)
        if ready(source_path, reference_path, current, requested):
            return {status: "Prepared source reused. You can run the edit.",
                    prepare_button: gr.update(interactive=False), run_button: gr.update(interactive=True)}
        if args.blender is None:
            raise gr.Error("Launch with --blender /path/to/blender to prepare a new GLB.")
        case = new_case(uid or Path(source_path).stem, case_root)
        copy_file(source_path, case / "source.glb")
        _save_reference(reference_path, case / "reference.png")
        write_json(case / "bbox.json", requested)
        if pipeline_cache[0] is not None:
            pipeline_cache[0]._offload()
        prepare_mesh(case, args.blender, args.feature_batch_size, progress)
        return {**clear_results(), current_case: str(case),
                source: gr.update(value=str(case / "source.glb"), visible=False),
                reference: str(case / "reference.png"),
                source_view: viewer_value(case / "source.glb", requested),
                reuse_choice: gr.update(choices=prepared_cases(case_root),
                                        value=case.name if mode == REUSE_SOURCE else None),
                prepare_button: gr.update(interactive=False),
                status: "Source prepared. You can run the edit.", run_button: gr.update(interactive=True)}

    def prepare(mode, uid, source, reference, current, view):
        yield from stream_operation("Prepare source", lambda report: prepare_source(
            mode, uid, source, reference, current, view, progress=report), status, log_ui)

    def generate(mode, source_path, reference_path, current, seed_value, view):
        def work(report):
            report("Validating edit inputs")
            if not source_path or not reference_path:
                raise gr.Error("Provide a source GLB and a reference image.")
            if not current:
                raise gr.Error("Prepare this source GLB before running the edit.")
            case = Path(current)
            if not (case / "source.glb").is_file():
                raise gr.Error("Prepare this source GLB before running the edit.")
            requested = viewer_region(view)
            prepared = prepared_dir(case)
            inputs = validate_case(case, prepared, requested, reference_path)
            if seed_value is None or seed_value != int(seed_value) or not 0 <= seed_value < 2 ** 32:
                raise gr.Error("Seed must be an integer in [0, 2**32).")
            run_seed = int(seed_value)
            report("Initializing inference pipeline")
            configure_backend()
            if pipeline_cache[0] is None:
                from trellis.pipelines.editverse3d import EditVerse3DPipeline
                pipeline_cache[0] = EditVerse3DPipeline(**pipeline_kwargs(args))
            report("Preparing inference request")
            inputs, output = start_case(inputs, case_root, output_root, run_seed, pipeline_cache[0].settings())
            products = execute(pipeline_cache[0], inputs, output, seed=run_seed,
                               frames=args.preview_frames, fps=15, progress=report)
            report("Preparing UI outputs")
            for path in products.values():
                product = Path(path)
                log_ui(f"Run edit: Result ready: {product.name} | bytes={product.stat().st_size}")
            return {**saved_results(output), current_case: str(inputs["case_dir"]),
                    source: gr.update(value=str(inputs["case_dir"] / "source.glb"), visible=False),
                    reference: str(inputs["reference"]),
                    source_view: viewer_value(inputs["case_dir"] / "source.glb", requested),
                    reuse_choice: gr.update(choices=prepared_cases(case_root),
                                            value=inputs["case_dir"].name if mode == REUSE_SOURCE else None),
                    prepare_button: gr.update(interactive=False),
                    status: "Saved results ready." if (output / "edited.glb").is_file()
                            else "Video ready. Export a GLB to view the edited object."}
        yield clear_results()
        yield from stream_operation("Run edit", work, status, log_ui)

    def export(current_run, texture_size):
        def work(report):
            if not current_run:
                raise gr.Error("Run an edit first.")
            report("Preparing GLB export")
            glb = export_existing(current_run, int(texture_size), report)
            report("Preparing UI outputs")
            log_ui(f"Export GLB: Result ready: {Path(glb).name} | bytes={Path(glb).stat().st_size}")
            return {glb_view: glb, downloads: result_files(current_run),
                    status: "GLB ready. Preview and downloads are available."}
        yield from stream_operation("Export GLB", work, status, log_ui)

    def inference_input_changed(source, reference, current, view):
        enabled = bool(view) and ready(source, reference, current, viewer_region(view))
        return {**clear_results(), run_button: gr.update(interactive=enabled),
                prepare_button: gr.update(interactive=bool(source and reference and view) and not enabled),
                status: status_html("Inputs updated. Click Run edit." if enabled
                                    else "Prepare the source before running.")}

    with gr.Blocks(title="EditVerse3D") as app:
        gr.Markdown("# EditVerse3D\nEdit a 3D object with a coarse region and a reference image.")
        input_mode = gr.Radio(choices=[NEW_SOURCE, REUSE_SOURCE], value=NEW_SOURCE,
                              label="Source input", elem_id="input-mode")
        current_case = gr.State(None)
        current_run = gr.State(None)
        source_uid = gr.State(None)
        with gr.Row(visible=False) as reuse_controls:
            reuse_choice = gr.Dropdown(choices=prepared_cases(case_root), label="Case",
                                       elem_id="prepared-case", scale=5)
            refresh_button = gr.Button("Refresh", scale=0, min_width=90)
        gallery = gr.Gallery([(str(example.thumbnail), example.label) for example in examples],
                             label="Examples — click to fill inputs", interactive=False,
                             columns=4, height="auto", allow_preview=False, selected_index=None,
                             object_fit="contain", buttons=[], fit_columns=False, elem_id="example-gallery")
        with gr.Row(equal_height=True, elem_id="input-previews"):
            with gr.Column(min_width=320):
                gr.Markdown("## Source object & edit region")
                with gr.Group(elem_id="source-panel"):
                    source = gr.File(label="Source and edit region", file_types=[".glb"], type="filepath",
                                     height=MODEL_VIEW_OPTIONS["height"], elem_id="source-upload")
                    with gr.Group(visible=False, elem_id="source-view-slot") as source_view_slot:
                        source_view = model_viewer(label="Source and edit region", elem_id="source-preview",
                                                   editable=True)
                    replace_source = gr.UploadButton("Change GLB", file_types=[".glb"], type="filepath",
                                                     visible=False, elem_id="replace-source", min_width=0)
            with gr.Column(min_width=320):
                gr.Markdown("## Reference image")
                reference = gr.Image(label="Reference image", type="filepath", image_mode="RGBA",
                                     height=MODEL_VIEW_OPTIONS["height"], elem_id="reference-image")
        gr.Markdown("Select **Move** or **Resize**, then drag the colored circles to adjust the box. "
                    "Drag elsewhere to orbit.")
        controls = []
        with gr.Accordion("Edit-region coordinates (source XYZ)", open=False):
            for label in ("Minimum", "Maximum"):
                with gr.Row():
                    for axis in range(3):
                        controls.append(gr.Textbox(value="", placeholder="XYZ"[axis],
                                                   label=f"{label} {'XYZ'[axis]}", min_width=80,
                                                   elem_classes="region-coordinate"))
            apply_button = gr.Button("Apply coordinates", interactive=False)
            gr.Markdown("Click **Apply coordinates** after typing or pasting bounds to update the box.")
        with gr.Row(elem_id="run-controls"):
            prepare_button = gr.Button("Prepare source", interactive=False, min_width=180)
            seed = gr.Number(value=42, precision=0, label="Seed", scale=0, min_width=140)
            run_button = gr.Button("Run edit", variant="primary", interactive=False, min_width=180)
        status = gr.HTML(label="Status", show_label=True, container=True,
                         value=status_html("Waiting for inputs"), elem_id="edit-status")
        with gr.Row(elem_id="export-controls"):
            texture = gr.Dropdown(choices=[("1024×1024", 1024), ("2048×2048", 2048), ("4096×4096", 4096)],
                                  value=1024, label="Texture resolution", scale=0, min_width=180)
            export_button = gr.Button("Export textured GLB", interactive=False, scale=0, min_width=220)
        with gr.Row():
            with gr.Column(min_width=320):
                result_video = gr.Video(label="Turntable preview", interactive=False, height=MODEL_VIEW_OPTIONS["height"],
                                        elem_id="turntable-preview")
            with gr.Column(min_width=320):
                glb_view = model_viewer(label="Edited object (GLB)", elem_id="edited-preview")
        downloads = gr.File(label="Result files", file_count="multiple", interactive=False, elem_id="result-files")
        result_outputs = [current_run, glb_view, result_video, downloads, export_button]
        input_outputs = [input_mode, reuse_controls, source_uid, current_case, source, source_view,
                         source_view_slot, reference, seed, texture, gallery,
                         *controls, apply_button, prepare_button, run_button, status,
                         replace_source, reuse_choice]
        input_mode.input(mode_changed, input_mode, [*input_outputs, *result_outputs],
                         concurrency_id="gpu", concurrency_limit=1, show_progress="hidden")
        reuse_choice.input(select_prepared, [input_mode, reuse_choice], [*input_outputs, *result_outputs],
                           concurrency_id="gpu", concurrency_limit=1, show_progress="hidden")
        refresh_button.click(refresh_prepared, [input_mode, reuse_choice], [*input_outputs, *result_outputs],
                             concurrency_id="gpu", concurrency_limit=1, show_progress="hidden")
        gallery.select(select_example, input_mode, [*input_outputs, *result_outputs],
                       concurrency_id="gpu", concurrency_limit=1, show_progress="hidden")
        source.upload(uploaded, source, [*input_outputs, *result_outputs],
                      concurrency_id="gpu", concurrency_limit=1, show_progress="hidden")
        source.clear(uploaded, source, [*input_outputs, *result_outputs],
                     concurrency_id="gpu", concurrency_limit=1, show_progress="hidden")
        replace_source.upload(uploaded, replace_source, [*input_outputs, *result_outputs],
                              concurrency_id="gpu", concurrency_limit=1, show_progress="hidden")
        source_view.input(region_dragged, [source_view, source, reference, current_case],
                          [*controls, prepare_button, run_button, status, *result_outputs],
                          concurrency_id="gpu", concurrency_limit=1, show_progress="hidden")
        apply_button.click(apply_coordinates, [source, reference, current_case, *controls],
                           [source_view, prepare_button, run_button, status, *result_outputs],
                           concurrency_id="gpu", concurrency_limit=1, show_progress="hidden")
        for component in (reference, seed):
            component.input(inference_input_changed, [source, reference, current_case, source_view],
                            [prepare_button, run_button, status, *result_outputs],
                            concurrency_id="gpu", concurrency_limit=1, show_progress="hidden")
        prepare_button.click(prepare, [input_mode, source_uid, source, reference, current_case, source_view],
                             [current_case, source, reference, source_view, status, prepare_button,
                              run_button, reuse_choice, *result_outputs],
                             concurrency_id="gpu", concurrency_limit=1, show_progress="hidden")
        run_button.click(generate, [input_mode, source, reference, current_case, seed, source_view],
                         [current_case, source, reference, source_view, prepare_button,
                          reuse_choice, *result_outputs, status],
                         concurrency_id="gpu", concurrency_limit=1, show_progress="hidden")
        export_button.click(export, [current_run, texture], [glb_view, downloads, status],
                            concurrency_id="gpu", concurrency_limit=1, show_progress="hidden")
    app.queue(max_size=8)
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples-dir", type=Path, default=EXAMPLES_ROOT)
    parser.add_argument("--case-root", type=Path, default=DATA_ROOT,
                        help="runtime cases and prepared inputs for examples and uploads")
    parser.add_argument("--output-root", type=Path, default=LOG_ROOT)
    parser.add_argument("--blender", type=Path,
                        help="path to the Blender 3.0.1 executable for uploaded GLB preparation")
    parser.add_argument("--feature-batch-size", type=int, default=1)
    parser.add_argument("--preview-frames", type=int, default=120)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    add_model_arguments(parser)
    args = parser.parse_args()
    if args.feature_batch_size < 1 or args.preview_frames < 1:
        parser.error("feature batch size and preview frame count must be positive")
    log_ui("Building UI")
    app = build_app(args)
    log_ui(f"Starting web service on {args.host}:{args.port}")
    app.launch(server_name=args.host, server_port=args.port, share=False, inbrowser=False, show_error=True,
               head=REFERENCE_IMAGE_HEAD, css=UI_CSS,
               allowed_paths=[str(args.examples_dir.resolve()), str(args.case_root.resolve()), str(args.output_root.resolve())])


if __name__ == "__main__":
    main()
