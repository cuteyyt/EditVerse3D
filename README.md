# EditVerse3D

**EditVerse3D: High-Quality 3D Object Editing with Region-Aware Learning**

Youtan Yin, Yanning Zhou, Jiacheng Wei, Xiaofeng Yang, Jun Zhang, Jiayang Bai, Jingwen Ye, Weidong Zhang, and Guosheng Lin · ECCV 2026

[Project page](https://editverse3d.github.io/) · [Paper](https://arxiv.org/abs/2607.07187)

This repository provides the official implementation of **EditVerse3D (ECCV 2026)**. EditVerse3D edits a 3D object using a coarse 3D bounding box and a reference image. This release includes data preparation for training, SS/SLat training, single-object inference and the Gradio app.

## Installation

### Python / Conda environment

#### Manual installation

First, refer to the [TRELLIS installation guide](https://github.com/microsoft/TRELLIS#-installation).

Then install the EditVerse3D dependencies:

- [requirements.txt](requirements.txt): additional dependencies for EditVerse3D.
- [demo/requirements.txt](demo/requirements.txt): optional Gradio UI.

#### Tested CUDA 11.8 installation

Run the installer on Linux with Conda, Git, the CUDA 11.8 toolkit (`nvcc`), and a visible NVIDIA GPU. It sets up the tested **Python 3.10, PyTorch 2.4.0 and CUDA 11.8** environment.

```bash
bash install.sh
conda activate editverse3d
```

### Blender installation

Install [Blender 3.0.1](https://download.blender.org/release/Blender3.0/blender-3.0.1-linux-x64.tar.xz) for data preparation.

Install its runtime libraries (Ubuntu example):

```bash
sudo apt-get install -y libxrender1 libxi6 libxkbcommon-x11-0 libsm6
```

Install preprocessing dependencies in Blender's bundled Python (set `BLENDER_DIR` to your installation path):

```bash
BLENDER_DIR="/path/to/blender-3.0.1-linux-x64"
BLENDER_PYTHON="$BLENDER_DIR/3.0/python/bin/python3.9"
"$BLENDER_PYTHON" -m ensurepip
"$BLENDER_PYTHON" -m pip install "numpy<2" pandas trimesh tqdm
BLENDER_PATH="$BLENDER_DIR/blender"
```

## Data preparation

For training, follow the [data preparation guide](data_pipeline/README.md) to download and preprocess the datasets.

## Model weights

| Model | Download |
| --- | --- |
| SS | [SS checkpoint](https://huggingface.co/cuteyyt/EditVerse3D/resolve/main/editverse3d_ss_fixed_gb96_s20k/ckpts/denoiser_step0020000.pt) |
| SLat | [SLat checkpoint](https://huggingface.co/cuteyyt/EditVerse3D/resolve/main/editverse3d_slat_fixed_gb96_s12p5k/ckpts/denoiser_step0012500.pt) |

From the root of a standalone clone, download both checkpoints to the default location used by the UI and CLI.

```bash
hf download cuteyyt/EditVerse3D \
  editverse3d_ss_fixed_gb96_s20k/ckpts/denoiser_step0020000.pt \
  editverse3d_slat_fixed_gb96_s12p5k/ckpts/denoiser_step0012500.pt \
  --local-dir logs/editverse3d
```

Required [TRELLIS](https://huggingface.co/microsoft/TRELLIS-image-large) and DINOv2 model files are downloaded automatically on first use.

To use an existing TRELLIS model directory, set `EDITVERSE3D_TRELLIS_MODEL`.

```bash
export EDITVERSE3D_TRELLIS_MODEL="/path/to/TRELLIS-image-large"
```

## UI

Launch the Gradio UI from the repository root.

```bash
python -m demo.app --blender "$BLENDER_PATH"
```

## Training

Launch training for each stage from the repository root.

```bash
DATA_ROOT="/path/to/prepared/partverse"
OUTPUT_ROOT="/path/to/training_outputs"

python trellis/train.py \
  --config trellis/configs/generation/editverse3d_ss_fixed_gb96_s20k.json \
  --data_dir "$DATA_ROOT/mesh_merged" \
  --output_dir "$OUTPUT_ROOT/ss"

python trellis/train.py \
  --config trellis/configs/generation/editverse3d_slat_fixed_gb96_s12p5k.json \
  --data_dir "$DATA_ROOT/mesh_merged" \
  --output_dir "$OUTPUT_ROOT/slat"
```

For more options, run `python trellis/train.py --help`.

## Inference

```bash
# Prepare one example. Skip this step if you already have a prepared case.
python -m demo.prepare mesh \
  --example d0c8bc409e2b4b65bb7f3d020a228e35_5 \
  --case-root "/path/to/demo" \
  --blender "$BLENDER_PATH"

# Use the case directory printed by the preparation command.
python trellis/infer_demo.py \
  --case-dir "/path/to/demo/<uid>_<timestamp>" \
  --output-root "/path/to/outputs" \
  --export-glb
```

## License and Acknowledgements

The EditVerse3D source code is released under the [MIT License](LICENSE). We thank the [TRELLIS](https://github.com/microsoft/TRELLIS) authors for sharing their code and pretrained models.

Third-party code retains its original licenses and copyright notices. These include the [TRELLIS MIT License](licenses/TRELLIS.txt), the [Apache 2.0 license for FlexiCubes](trellis/representations/mesh/flexicubes/LICENSE.txt), and the [Gaussian-Splatting License](licenses/Gaussian-Splatting.txt) for the rendering code and utilities derived from Gaussian Splatting. The latter license limits use of those components to non-commercial research and evaluation.

## Citation

```bibtex
@inproceedings{yin2026editverse3d,
  title     = {EditVerse3D: High-Quality 3D Object Editing with Region-Aware Learning},
  author    = {Yin, Youtan and Zhou, Yanning and Wei, Jiacheng and Yang, Xiaofeng and Zhang, Jun and Bai, Jiayang and Ye, Jingwen and Zhang, Weidong and Lin, Guosheng},
  booktitle = {Computer Vision -- ECCV 2026},
  series    = {Lecture Notes in Computer Science},
  volume    = {17010},
  pages     = {494--514},
  year      = {2026},
  doi       = {10.1007/978-3-032-36839-3_27}
}
```
