# Data preparation

This guide describes data preparation for EditVerse3D. Follow [Installation](../README.md#installation) to set up the Python environment and Blender before starting. Run the commands below from the repository root.

## 1. Download the original dataset

Extract each dataset into its own `INPUT_ROOT`:

| Dataset | Required archives |
|---|---|
| [PartVerse](https://huggingface.co/datasets/dscdyc/partverse/tree/main) | `normalized_glbs.tar.gz.00`, `normalized_glbs.tar.gz.01`, `anno_infos.tar.gz` |
| [PartObjaverse-Tiny](https://huggingface.co/datasets/yhyang-myron/PartObjaverse-Tiny/tree/main) | `PartObjaverse-Tiny_mesh.zip`, `PartObjaverse-Tiny_instance_gt.zip` |

Concatenate the PartVerse mesh archives in `.00`, `.01` order before extraction.

Expected outputs under `INPUT_ROOT`: `normalized_glbs/` and `anno_infos/` for PartVerse, or `PartObjaverse-Tiny_mesh/` and `PartObjaverse-Tiny_instance_gt/` for PartObjaverse-Tiny.

## 2. Configure paths

Set the paths for one dataset. Keep the final prepared directory name equal to the dataset identifier:

```bash
DATASET=partverse                          # training
INPUT_ROOT="/path/to/original/partverse"
DATA_ROOT="/path/to/prepared/partverse"

# For PartObjaverse-Tiny, replace the three assignments above with:
# DATASET=PartObjaverse-Tiny
# INPUT_ROOT="/path/to/original/PartObjaverse-Tiny"
# DATA_ROOT="/path/to/prepared/PartObjaverse-Tiny"

BLENDER_PATH="/path/to/blender-3.0.1-linux-x64/blender"
```

## 3. Split the objects

```bash
RUN_ID=$(date +%Y%m%d%H%M%S)
"$BLENDER_PATH" -b -P data_pipeline/blender/split_geometry.py -- \
  --dataset "$DATASET" --input_root "$INPUT_ROOT" --output_root "$DATA_ROOT" \
  --report_id "$RUN_ID"
```

Expected outputs under `DATA_ROOT`:

- `mesh_merged/raw/<uid>.glb`: complete target objects.
- `mesh_remain/raw/<uid>_<label>.glb`: objects with the selected part removed.
- `mesh_isolated/raw/<uid>_<label>.glb`: isolated parts.
- `mesh_merged/segment/<uid>.json`: mapped part labels.
- `split_reports/`: split completion reports.

## 4. Initialize metadata

Initialize metadata for the three output branches. If the raw GLBs are already split, start at this step.

```bash
for branch in mesh_merged mesh_remain mesh_isolated; do
  python -m data_pipeline init-metadata --data_root "$DATA_ROOT/$branch"
done
```

Merge the split report only if you ran step 3.

```bash
python -m data_pipeline merge-reports --data_root "$DATA_ROOT" \
  --task split --report-id "$RUN_ID" --expected-world-size 1
```

Initialization is for a new prepared directory. On subsequent runs, keep the existing metadata and merge the new stage reports instead of reinitializing.

Expected outputs: `metadata.csv` under each mesh branch, `error.csv` for recorded preprocessing failures, and `mesh_merged/error_split.csv` for split failures. Completion statistics are printed in the terminal.

## 5. Render and encode the objects

Define `run_stage` once before running the commands below. It runs a processing stage and merges its completion report into `metadata.csv` for subsequent stages.

```bash
run_stage() {
  local command="$1" branch="$2" task="$3"
  shift 3
  local run_id
  run_id=$(date +%Y%m%d%H%M%S)
  python -m data_pipeline "$command" --data_root "$branch" \
    --report_id "$run_id" "$@" || return
  python -m data_pipeline merge-reports --data_root "$branch" \
    --task "$task" --report-id "$run_id" --expected-world-size 1
}
```

Render the complete objects first. Their normalization transforms are shared by the corresponding remaining and isolated meshes through `--joint_norm`.

```bash
run_stage render-trellis "$DATA_ROOT/mesh_merged" renders150 \
  --num_views 150 --resolution 512 --blender_path "$BLENDER_PATH"
run_stage validate-render "$DATA_ROOT/mesh_merged" renders150 \
  --num_views 150 --resolution 512

for branch in mesh_remain mesh_isolated; do
  run_stage render-trellis "$DATA_ROOT/$branch" renders150norm \
    --num_views 150 --resolution 512 --joint_norm --blender_path "$BLENDER_PATH"
  run_stage validate-render "$DATA_ROOT/$branch" renders150norm \
    --num_views 150 --resolution 512 --joint_norm
done

run_stage voxelize "$DATA_ROOT/mesh_merged" voxelized
run_stage extract-dino "$DATA_ROOT/mesh_merged" enc_dinov2_feature
run_stage encode-ss "$DATA_ROOT/mesh_merged" enc_ss_latent
run_stage encode-slat "$DATA_ROOT/mesh_merged" enc_slat_latent

run_stage voxelize "$DATA_ROOT/mesh_remain" norm_voxelized --joint_norm
run_stage extract-dino "$DATA_ROOT/mesh_remain" norm_enc_dinov2_feature --joint_norm
run_stage encode-ss "$DATA_ROOT/mesh_remain" norm_enc_ss_latent --joint_norm
run_stage encode-slat "$DATA_ROOT/mesh_remain" norm_enc_slat_latent --joint_norm

run_stage voxelize "$DATA_ROOT/mesh_isolated" norm_voxelized --joint_norm
```

Each branch stores its normalization in `normalization/<instance>.json`.
The `self` entry records the object's own scale and offset. For paired objects,
`joint` uses the complete object's scale and offset.

Each render folder contains PNGs and a `transforms.json` camera record. Its
`frames` list stores each image's `file_path`, `camera_angle_x` and
`transform_matrix`. Rendering an incomplete image set reuses its saved cameras.
DINO feature extraction reads the 150-view images and voxels. Voxelization
reads the normalized triangle mesh from the corresponding `meshes/` directory.
The isolated voxels define the edit bounding box.

## 6. Render the reference images

Prepare 24 reference views; training samples one view for each edit pair:

```bash
run_stage render-trellis "$DATA_ROOT/mesh_isolated" renders24 \
  --num_views 24 --resolution 1024 --blender_path "$BLENDER_PATH"
run_stage validate-render "$DATA_ROOT/mesh_isolated" renders24 \
  --num_views 24 --resolution 1024
```

Expected outputs: `mesh_isolated/renders/24/<uid>_<label>/` under `DATA_ROOT`.

Reference images normalize the isolated part independently. The latent input, target, and edit box remain in the shared complete-object coordinate system.

Training selects eligible pairs from the three branches' completion flags and error records. It checks edit-mask validity while loading samples and retries invalid samples within a bounded limit.

## Expected output structure

The main outputs under the prepared training dataset's `DATA_ROOT` are shown below.

```text
<DATA_ROOT>/
├── mesh_merged/
│   ├── raw/
│   ├── normalization/
│   ├── renders/150/
│   ├── trellis/renders150/
│   │   ├── meshes/
│   │   ├── voxels/
│   │   ├── features/
│   │   ├── ss_latents/
│   │   └── slat_latents/
│   └── metadata.csv
├── mesh_remain/
│   ├── raw/
│   ├── normalization/
│   ├── renders/150norm/
│   ├── trellis/renders150norm/
│   │   ├── meshes/
│   │   ├── voxels/
│   │   ├── features/
│   │   ├── ss_latents/
│   │   └── slat_latents/
│   └── metadata.csv
└── mesh_isolated/
    ├── raw/
    ├── normalization/
    ├── renders/
    │   ├── 24/
    │   └── 150norm/
    ├── trellis/renders150norm/
    │   ├── meshes/
    │   └── voxels/
    └── metadata.csv
```
