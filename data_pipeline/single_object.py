"""Render and encode a single GLB for UI and CLI editing."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from queue import Queue

import numpy as np

from trellis.utils.backend import configure_backend


REPO_ROOT = Path(__file__).resolve().parents[1]
Y_UP_TO_Z_UP = np.array([[1, 0, 0, 0], [0, 0, -1, 0],
                         [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.float64)


def transform_box(bounds, transform):
    bounds = np.asarray(bounds, dtype=np.float64)
    transform = np.asarray(transform, dtype=np.float64)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError("coordinate transform must be a finite 4x4 matrix")
    corners = np.array([[bounds[i, 0], bounds[j, 1], bounds[k, 2], 1]
                        for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    points = (corners @ transform.T)[:, :3]
    return np.stack([points.min(0), points.max(0)])


def mesh_bounds(source):
    import trimesh

    scene = trimesh.load(source, force="scene", process=False)
    bounds = scene.bounds
    if bounds is None or not np.isfinite(bounds).all() or not (bounds[1] > bounds[0]).any():
        raise ValueError("source GLB has no finite mesh geometry")
    return bounds


def load_source(prepared):
    prepared = Path(prepared)
    with np.load(prepared / "ss_latent.npz", allow_pickle=False) as data:
        ss = data["mean"].copy()
    with np.load(prepared / "slat_latent.npz", allow_pickle=False) as data:
        feats, coords = data["feats"].copy(), data["coords"].copy()
    if ss.shape != (8, 16, 16, 16) or not np.issubdtype(ss.dtype, np.floating) or not np.isfinite(ss).all():
        raise ValueError("source SS latent must be finite float [8,16,16,16]")
    if (coords.ndim != 2 or coords.shape[1] != 3 or not len(coords)
            or not np.issubdtype(coords.dtype, np.integer)
            or (coords < 0).any() or (coords >= 64).any()
            or len(np.unique(coords, axis=0)) != len(coords)):
        raise ValueError("source SLat coordinates must be unique integer [N,3] in [0,64)")
    if (feats.shape != (len(coords), 8) or not np.issubdtype(feats.dtype, np.floating)
            or not np.isfinite(feats).all()):
        raise ValueError("source SLat features must be finite float [N,8]")
    return ss, feats, coords


def prepare_source(source, destination, region, blender_path, batch_size=1, progress=print):
    """Jointly normalize the source and user box, then render and encode the source."""
    from data_pipeline.runtime import atomic_write_text
    from data_pipeline.stages.render_common import get_gpu_ids
    from data_pipeline.stages.render_trellis import render_worker

    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source.suffix.lower() != ".glb" or not source.is_file():
        raise FileNotFoundError(source)
    if batch_size < 1:
        raise ValueError("feature batch size must be positive")
    if destination.exists():
        raise FileExistsError(f"reuse this prepared case or create a new case: {destination}")
    blender_path = Path(blender_path).expanduser().resolve()
    if not blender_path.is_file():
        raise FileNotFoundError(f"Blender executable not found: {blender_path}")
    configure_backend()
    bounds = mesh_bounds(source)
    union = np.stack([np.minimum(bounds[0], region[0]), np.maximum(bounds[1], region[1])])
    union = transform_box(union, Y_UP_TO_Z_UP)
    scale = 1.0 / float((union[1] - union[0]).max())
    offset = -(union[0] + union[1]) / 2 * scale
    affine = np.eye(4)
    affine[:3, :3] *= scale
    affine[:3, 3] = offset
    renders = destination / "renders"
    renders.mkdir(parents=True, exist_ok=False)
    atomic_write_text(renders / "normalization_factors.json", json.dumps(
        {"scale": scale, "offset": offset.tolist()}, indent=2, allow_nan=False) + "\n")
    queue = Queue()
    queue.put(get_gpu_ids()[0])
    progress("Rendering source: 150 views at 512px")
    render_worker(source, renders, blender_path,
                  REPO_ROOT / "data_pipeline/blender/render_trellis.py",
                  renders / "normalization_factors.json", 150, 512, False, queue)
    command = [sys.executable, "-B", "-u", "-m", "data_pipeline.single_object", str(destination),
               "--batch-size", str(batch_size)]
    with subprocess.Popen(command, cwd=REPO_ROOT, stdout=subprocess.PIPE, text=True,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as worker:
        for line in worker.stdout:
            print(line, end="", flush=True)
            if line.startswith("[prepare] "):
                progress(line.removeprefix("[prepare] ").strip())
        if worker.wait() != 0:
            raise subprocess.CalledProcessError(worker.returncode, command)
    load_source(destination)
    atomic_write_text(destination / "normalization.json", json.dumps(
        {"source_to_model": (affine @ Y_UP_TO_Z_UP).tolist()}, indent=2, allow_nan=False) + "\n")
    progress(f"Source prepared: {destination}")
    return destination


def encode_source(prepared, batch_size):
    configure_backend()
    import torch
    import utils3d
    import trellis.models as models
    import trellis.modules.sparse as sp
    from data_pipeline.runtime import atomic_savez_compressed
    from data_pipeline.stages.voxelize import _voxelize
    from data_pipeline.stages.encode_ss import DEFAULT_SS_ENCODER, get_voxels
    from data_pipeline.stages.encode_slat import DEFAULT_SLAT_ENCODER
    from data_pipeline.stages.extract_dino import extract_features
    from trellis.inference_common import load_dinov2

    prepared = Path(prepared)
    renders = prepared / "renders"
    voxels = prepared / "voxels.ply"
    print("[prepare] Voxelizing source", flush=True)
    _voxelize(renders / "mesh.ply", voxels)
    with torch.no_grad():
        print("[prepare] Encoding source SS", flush=True)
        encoder = models.from_pretrained(DEFAULT_SS_ENCODER).eval().cuda()
        latent = encoder(get_voxels(voxels)[None].float().cuda(), sample_posterior=False)
        if not torch.isfinite(latent).all().item():
            raise ValueError("non-finite SS latent")
        atomic_savez_compressed(prepared / "ss_latent.npz", mean=latent[0].cpu().numpy())
        encoder.cpu()
        del encoder, latent
        torch.cuda.empty_cache()

        print("[prepare] Extracting source DINO features", flush=True)
        model, transform = load_dinov2()
        frames = json.loads((renders / "transforms.json").read_text(encoding="utf-8"))["frames"]
        feature = extract_features(model, transform, renders, frames,
                                   utils3d.io.read_ply(voxels)[0], batch_size)
        model.cpu()
        del model
        torch.cuda.empty_cache()

        print("[prepare] Encoding source SLat", flush=True)
        encoder = models.from_pretrained(DEFAULT_SLAT_ENCODER).eval().cuda()
        source = sp.SparseTensor(
            feats=torch.from_numpy(feature["patchtokens"]).float(),
            coords=torch.cat([torch.zeros(len(feature["indices"]), 1).int(),
                              torch.from_numpy(feature["indices"]).int()], dim=1),
        ).cuda()
        latent = encoder(source, sample_posterior=False)
        if not torch.isfinite(latent.feats).all().item():
            raise ValueError("non-finite SLat latent")
        atomic_savez_compressed(prepared / "slat_latent.npz",
                               feats=latent.feats.cpu().numpy().astype(np.float32),
                               coords=latent.coords[:, 1:].cpu().numpy().astype(np.uint8))


def main():
    parser = argparse.ArgumentParser(description="Encode a single-object render set.")
    parser.add_argument("prepared", type=Path)
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    encode_source(args.prepared, args.batch_size)


if __name__ == "__main__":
    main()
