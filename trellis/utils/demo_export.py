"""Preview and export helpers for a single raw SLat latent."""

from __future__ import annotations

import gc
import os
from pathlib import Path

import numpy as np

from demo.progress import steps


GLB_MESH_SETTINGS = {
    "simplify": True,
    "simplify_ratio": 0.95,
    "fill_holes": True,
    "fill_holes_max_hole_size": 0.04,
    "fill_holes_max_hole_nbe": int(250 * np.sqrt(1 - 0.95)),
    "fill_holes_resolution": 1024,
    "fill_holes_num_views": 1000,
}


def source_transform(normalization):
    transform = np.linalg.inv(np.asarray(normalization["source_to_model"], dtype=np.float64))
    scale = np.linalg.norm(transform[:3, 0])
    rotation = transform[:3, :3] / scale
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5) or np.linalg.det(rotation) < 0:
        raise ValueError("export requires a uniform scale and proper rotation")
    return transform


def _atomic_product(path, producer):
    path = Path(path)
    tmp = path.with_name(f".{path.stem}.tmp.{os.getpid()}{path.suffix}")
    try:
        producer(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def preview(output_dir, frames=300, fps=30, progress=print):
    import imageio.v2 as imageio
    import torch
    from trellis.utils.slat_decode import load_slat_decoder, load_slat_sparse
    from trellis.utils.render_utils import render_video

    if frames < 1 or fps <= 0:
        raise ValueError("preview frame count and frame rate must be positive")
    output_dir = Path(output_dir)
    decoder = latent = gaussian = video = None
    try:
        with torch.no_grad():
            progress("Decoding Gaussian appearance")
            decoder = load_slat_decoder("gaussian")
            latent = load_slat_sparse(output_dir / "slat_latent.npz")
            gaussian = decoder(latent)[0]
            decoder.cpu()
            progress("Rendering turntable preview")
            video = render_video(gaussian, num_frames=frames, resolution=512, verbose=False,
                                 progress_callback=lambda done, total: steps(
                                     progress, "Rendering turntable preview", done, total, "frames"))["color"]
            progress("Writing turntable video")
            _atomic_product(output_dir / "preview.mp4",
                            lambda p: imageio.mimsave(str(p), video, fps=fps))
        return {"preview": str(output_dir / "preview.mp4")}
    finally:
        del decoder, latent, gaussian, video
        gc.collect()
        torch.cuda.empty_cache()


def export_glb(output_dir, normalization, texture_size=1024, progress=print):
    """Postprocess native mesh geometry and bake its Gaussian appearance."""
    import torch
    import trimesh
    from PIL import Image
    from trellis.utils.slat_decode import load_slat_decoder, load_slat_sparse
    from trellis.utils.render_utils import render_multiview
    from trellis.utils.texture_bake import parametrize_mesh, bake_texture
    from trellis.utils.mesh_postprocess import postprocess_mesh

    if texture_size not in {1024, 2048, 4096}:
        raise ValueError("texture size must be 1024, 2048, or 4096")
    output_dir = Path(output_dir)
    latent = gs_decoder = mesh_decoder = gaussian = mesh = observations = None
    try:
        with torch.no_grad():
            progress("Loading export latent")
            latent = load_slat_sparse(output_dir / "slat_latent.npz")
            progress("Decoding Gaussian appearance")
            gs_decoder = load_slat_decoder("gaussian")
            gaussian = gs_decoder(latent)[0]
            gs_decoder.cpu()
            progress("Decoding mesh geometry")
            mesh_decoder = load_slat_decoder("mesh")
            mesh = mesh_decoder(latent)[0]
            mesh_decoder.cpu()
            if not mesh.success:
                raise RuntimeError("mesh decoder returned empty geometry; preview remains available")
            vertices, faces = mesh.vertices.cpu().numpy(), mesh.faces.cpu().numpy()
            progress("Postprocessing mesh geometry")
            vertices, faces = postprocess_mesh(vertices, faces, **GLB_MESH_SETTINGS, verbose=True)
            progress("Unwrapping mesh UVs")
            vertices, faces, uvs = parametrize_mesh(vertices, faces)
            progress("Rendering 100 texture-baking views")
            observations, extrinsics, intrinsics = render_multiview(
                gaussian, resolution=1024, nviews=100,
                progress_callback=lambda done, total: steps(
                    progress, "Rendering texture-baking views", done, total, "views"))
            masks = [np.any(observation > 0, axis=-1) for observation in observations]
            extrinsics = [extr.cpu().numpy() for extr in extrinsics]
            intrinsics = [intr.cpu().numpy() for intr in intrinsics]
        progress("Baking GLB texture")
        with torch.enable_grad():
            texture = bake_texture(vertices, faces, uvs, observations, masks, extrinsics, intrinsics,
                                   texture_size=texture_size, lambda_tv=0.01, verbose=True,
                                   progress_callback=lambda message, done, total: steps(
                                       progress, message, done, total,
                                       "iterations" if message == "Baking GLB texture" else "views"))
        progress("Writing textured GLB")
        transform = source_transform(normalization)
        vertices = trimesh.transform_points(vertices, transform)
        material = trimesh.visual.material.PBRMaterial(
            metallicFactor=0.0, roughnessFactor=1.0, baseColorTexture=Image.fromarray(texture),
            baseColorFactor=np.array([255, 255, 255, 255], dtype=np.uint8))
        result = trimesh.Trimesh(vertices=vertices, faces=faces, process=False,
                                 visual=trimesh.visual.TextureVisuals(uv=uvs, material=material))
        _atomic_product(output_dir / "edited.glb", lambda p: p.write_bytes(result.export(file_type="glb")))
        return str(output_dir / "edited.glb")
    finally:
        del latent, gs_decoder, mesh_decoder, gaussian, mesh, observations
        gc.collect()
        torch.cuda.empty_cache()
