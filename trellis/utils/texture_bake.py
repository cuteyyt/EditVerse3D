"""Texture parametrization/baking from Microsoft TRELLIS (MIT).

Source: microsoft/TRELLIS, trellis/utils/postprocessing_utils.py.
See licenses/TRELLIS.txt for the retained copyright and license.
Only the texture helpers are included; the demo preserves decoded mesh faces.
"""

from typing import List

import cv2
import numpy as np
import torch
import utils3d
import nvdiffrast.torch as dr
from tqdm import tqdm


def parametrize_mesh(vertices: np.array, faces: np.array):
    """Parametrize a mesh with native xatlas defaults in a separate CPU worker."""
    from demo.uv import parametrize_in_process

    return parametrize_in_process(vertices, faces)


def bake_texture(
    vertices: np.array,
    faces: np.array,
    uvs: np.array,
    observations: List[np.array],
    masks: List[np.array],
    extrinsics: List[np.array],
    intrinsics: List[np.array],
    texture_size: int = 2048,
    near: float = 0.1,
    far: float = 10.0,
    lambda_tv: float = 1e-2,
    verbose: bool = False,
    progress_callback=None,
):
    """
    Bake texture to a mesh from multiple observations.

    Args:
        vertices (np.array): Vertices of the mesh. Shape (V, 3).
        faces (np.array): Faces of the mesh. Shape (F, 3).
        uvs (np.array): UV coordinates of the mesh. Shape (V, 2).
        observations (List[np.array]): List of observations. Each observation is a 2D image. Shape (H, W, 3).
        masks (List[np.array]): List of masks. Each mask is a 2D image. Shape (H, W).
        extrinsics (List[np.array]): List of extrinsics. Shape (4, 4).
        intrinsics (List[np.array]): List of intrinsics. Shape (3, 3).
        texture_size (int): Size of the texture.
        near (float): Near plane of the camera.
        far (float): Far plane of the camera.
        lambda_tv (float): Weight of total variation loss in optimization.
        verbose (bool): Whether to print progress.
        progress_callback: Optional (stage, completed, total) reporter.
    """
    vertices = torch.tensor(vertices).cuda()
    faces = torch.tensor(faces.astype(np.int32)).cuda()
    uvs = torch.tensor(uvs).cuda()
    observations = [torch.tensor(obs / 255.0).float().cuda() for obs in observations]
    masks = [torch.tensor(m>0).bool().cuda() for m in masks]
    views = [utils3d.torch.extrinsics_to_view(torch.tensor(extr).cuda()) for extr in extrinsics]
    projections = [utils3d.torch.intrinsics_to_perspective(torch.tensor(intr).cuda(), near, far) for intr in intrinsics]

    rastctx = utils3d.torch.RastContext(backend='cuda')
    observations = [observations.flip(0) for observations in observations]
    masks = [m.flip(0) for m in masks]
    _uv = []
    _uv_dr = []
    if progress_callback is not None:
        progress_callback('Preparing texture-baking UV views', 0, len(views))
    for index, (observation, view, projection) in enumerate(tqdm(zip(observations, views, projections), total=len(views), disable=not verbose, desc='Texture baking (opt): UV'), 1):
        with torch.no_grad():
            rast = utils3d.torch.rasterize_triangle_faces(
                rastctx, vertices[None], faces, observation.shape[1], observation.shape[0], uv=uvs[None], view=view, projection=projection
            )
            _uv.append(rast['uv'].detach())
            _uv_dr.append(rast['uv_dr'].detach())
        if progress_callback is not None:
            progress_callback('Preparing texture-baking UV views', index, len(views))

    texture = torch.nn.Parameter(torch.zeros((1, texture_size, texture_size, 3), dtype=torch.float32).cuda())
    optimizer = torch.optim.Adam([texture], betas=(0.5, 0.9), lr=1e-2)

    def cosine_anealing(optimizer, step, total_steps, start_lr, end_lr):
        return end_lr + 0.5 * (start_lr - end_lr) * (1 + np.cos(np.pi * step / total_steps))

    def tv_loss(texture):
        return torch.nn.functional.l1_loss(texture[:, :-1, :, :], texture[:, 1:, :, :]) + \
               torch.nn.functional.l1_loss(texture[:, :, :-1, :], texture[:, :, 1:, :])

    total_steps = 2500
    if progress_callback is not None:
        progress_callback('Baking GLB texture', 0, total_steps)
    with tqdm(total=total_steps, disable=not verbose, desc='Texture baking (opt): optimizing') as pbar:
        for step in range(total_steps):
            optimizer.zero_grad()
            selected = np.random.randint(0, len(views))
            uv, uv_dr, observation, mask = _uv[selected], _uv_dr[selected], observations[selected], masks[selected]
            render = dr.texture(texture, uv, uv_dr)[0]
            loss = torch.nn.functional.l1_loss(render[mask], observation[mask])
            if lambda_tv > 0:
                loss += lambda_tv * tv_loss(texture)
            loss.backward()
            optimizer.step()
            # annealing
            optimizer.param_groups[0]['lr'] = cosine_anealing(optimizer, step, total_steps, 1e-2, 1e-5)
            pbar.set_postfix({'loss': loss.item()})
            pbar.update()
            if progress_callback is not None:
                progress_callback('Baking GLB texture', step + 1, total_steps)
    texture = np.clip(texture[0].flip(0).detach().cpu().numpy() * 255, 0, 255).astype(np.uint8)
    mask = 1 - utils3d.torch.rasterize_triangle_faces(
        rastctx, (uvs * 2 - 1)[None], faces, texture_size, texture_size
    )['mask'][0].detach().cpu().numpy().astype(np.uint8)
    texture = cv2.inpaint(texture, mask, 3, cv2.INPAINT_TELEA)

    return texture
