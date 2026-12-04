"""Shared GLB display settings; downloaded and exported files stay unchanged."""

from pathlib import Path


MODEL_VIEW_OPTIONS = {"height": 400, "camera_position": (90.0, 70.0, None)}

VIEWER_HTML = """
<div class="model-view">
  <span class="model-label">${label}</span>
  <canvas aria-label="${label}"></canvas>
  <svg class="region-overlay" aria-label="3D edit region"></svg>
  <div class="region-tools" hidden>
    <button type="button" data-mode="move" aria-pressed="false">Move</button>
    <button type="button" data-mode="resize" aria-pressed="true">Resize</button>
    <span>Drag handles · drag elsewhere to orbit</span>
  </div>
  <div class="model-message" role="status">Choose an object to preview.</div>
  <div class="model-tools">
    <button type="button" class="model-reset" aria-label="Reset camera" title="Reset camera" disabled>↺</button>
    <a class="model-download" aria-label="Download GLB" title="Download GLB" hidden>↓</a>
  </div>
</div>
"""

VIEWER_CSS = """
.model-view { position: relative;
    height: calc(${height}px - 2 * var(--block-border-width, 1px)); background: white; }
.model-label { position: absolute; top: var(--block-label-margin); left: var(--block-label-margin);
    z-index: var(--layer-2); padding: var(--block-label-padding);
    border: var(--block-label-border-width) solid var(--block-label-border-color);
    border-top: none; border-left: none; border-radius: var(--block-label-radius);
    background: var(--block-label-background-fill); color: var(--block-label-text-color);
    font-weight: var(--block-label-text-weight); font-size: var(--block-label-text-size);
    line-height: var(--line-sm); box-shadow: var(--block-label-shadow); pointer-events: none; }
canvas { display: block; width: 100%; height: 100%; touch-action: none; outline: none; }
.model-message { position: absolute; inset: 0; display: grid; place-items: center;
                 padding: 24px; color: #666; text-align: center; pointer-events: none; }
.model-message[hidden], .model-download[hidden] { display: none; }
.model-tools { position: absolute; top: 6px; right: 6px; display: flex; gap: 4px; }
.model-tools button, .model-tools a { width: 28px; height: 28px; display: grid;
    place-items: center; border: 1px solid #ddd; border-radius: 4px; background: white;
    color: #666; font-size: 20px; line-height: 1; padding: 0; margin: 0;
    box-sizing: border-box; text-decoration: none; cursor: pointer; }
.model-tools button:disabled { visibility: hidden; }
.region-overlay { position: absolute; inset: 0; width: 100%; height: 100%;
    overflow: hidden; pointer-events: none; }
.region-handle { pointer-events: all; cursor: grab; touch-action: none; }
.region-handle:active { cursor: grabbing; }
.region-handle:focus { outline: none; }
.region-handle:focus .handle-marker { stroke: #222; stroke-width: 3; }
.region-tools { position: absolute; bottom: 8px; left: 8px; right: 8px;
    display: flex; align-items: center; flex-wrap: wrap; gap: 5px; }
.region-tools[hidden] { display: none; }
.region-tools button { padding: 3px 9px; border: 1px solid #ddd; border-radius: 4px;
    background: white; color: #555; cursor: pointer; font-size: 13px; }
.region-tools button[aria-pressed=true] { background: #fff0f8; border-color: #cc3388; color: #a32669; }
.region-tools span { font-size: 12px; background: #ffffffdd; color: #666; padding: 2px 5px; }
"""

# Use the Babylon Viewer already served by the pinned Gradio 6.13.0 bundle.
VIEWER_JS = """
let controller = null;
let sceneDetails = null;
let revision = 0;
let loadedURL = null;
let regionEditor = null;

function cameraPose() {
    const camera = sceneDetails.camera;
    camera.alpha = props.camera_position[0] * Math.PI / 180;
    camera.beta = props.camera_position[1] * Math.PI / 180;
    if (props.camera_position[2] !== null) camera.radius = props.camera_position[2];
    sceneDetails.markSceneMutated();
}

async function display() {
    const file = props.editable ? props.value?.file : props.value;
    if (file?.url && file.url === loadedURL && sceneDetails) {
        regionEditor?.refresh();
        return;
    }
    const currentRevision = ++revision;
    regionEditor?.dispose();
    regionEditor = null;
    if (controller) controller.dispose();
    controller = null;
    sceneDetails = null;
    const canvas = element.querySelector('canvas');
    const message = element.querySelector('.model-message');
    const reset = element.querySelector('.model-reset');
    const download = element.querySelector('.model-download');
    loadedURL = null;
    canvas._editVerseViewer = null;
    reset.disabled = true;
    download.hidden = true;
    message.hidden = false;
    message.textContent = file ? 'Loading object…' : 'Choose an object to preview.';
    canvas.style.visibility = file ? 'visible' : 'hidden';
    if (!file) return;

    try {
        const {cx: Babylon} = await import(new URL('./assets/index-CDrXokXW.js', document.baseURI));
        if (currentRevision !== revision || !canvas.isConnected) return;
        let loadedDetails;
        const viewer = await Babylon.CreateViewerForCanvas(canvas, {
            clearColor: [1, 1, 1, 1], useRightHandedSystem: true,
            animationAutoPlay: true, cameraAutoOrbit: {enabled: false},
            onInitialized: details => { loadedDetails = details; },
        });
        if (currentRevision !== revision) { viewer.dispose(); return; }
        controller = viewer;
        await viewer.loadModel(file.url);
        if (currentRevision !== revision) return;
        sceneDetails = loadedDetails;
        loadedURL = file.url;

        // The texture contains rendered appearance. Display it without relighting.
        const {scene, camera} = sceneDetails;
        for (const material of scene.materials) material.unlit = true;
        scene.imageProcessingConfiguration.toneMappingEnabled = false;
        scene.imageProcessingConfiguration.exposure = 1;
        scene.imageProcessingConfiguration.contrast = 1;
        camera.lowerRadiusLimit = 0.1;
        const sensitivity = () => {
            camera.wheelPrecision = 250 / camera.radius;
            camera.panningSensibility = 10000 / camera.radius;
        };
        camera.onAfterCheckInputsObservable.add(sensitivity);
        sensitivity();
        cameraPose();
        canvas._editVerseViewer = sceneDetails;
        reset.disabled = false;
        download.href = file.url;
        download.download = file.orig_name;
        download.hidden = false;
        message.hidden = true;
        if (props.editable) {
            regionEditor = createRegionEditor(element, props, trigger, sceneDetails);
            regionEditor.frame();
        }
    } catch (error) {
        if (currentRevision !== revision) return;
        message.textContent = 'Unable to display this object. See the browser console.';
        console.error('EditVerse3D viewer:', error);
    }
}

element.addEventListener('click', event => {
    if (event.target.closest('.model-reset') && controller && sceneDetails) {
        if (!regionEditor) controller.resetCamera();
        cameraPose();
        regionEditor?.frame();
    }
});
watch('value', display);
display();
"""


def model_viewer(value=None, *, label, elem_id, editable=False):
    """Render a GLB, optionally returning a draggable source-coordinate box."""
    import gradio as gr
    from gradio.data_classes import FileData, GradioModel

    class RegionData(GradioModel):
        file: FileData
        bounds: list[list[float]]

    class GLBView(gr.HTML):
        data_model = RegionData if editable else FileData

        def postprocess(self, value):
            if value is None:
                return None
            if editable:
                return RegionData(file=FileData(path=str(value["path"]), orig_name=Path(value["path"]).name),
                                  bounds=value["bounds"])
            return FileData(path=str(value), orig_name=Path(value).name)

        def preprocess(self, value):
            return value.model_dump() if value is not None else None

        def api_info(self):
            return self.data_model.model_json_schema()

    javascript = VIEWER_JS
    if editable:
        javascript = Path(__file__).with_name("region_editor.js").read_text(encoding="utf-8") + "\n" + javascript

    return GLBView(value=value, label=label, elem_id=elem_id, elem_classes="glb-viewer", show_label=False,
                   container=True, padding=False, html_template=VIEWER_HTML,
                   css_template=VIEWER_CSS, js_on_load=javascript, apply_default_css=False,
                   editable=editable,
                   **MODEL_VIEW_OPTIONS)
