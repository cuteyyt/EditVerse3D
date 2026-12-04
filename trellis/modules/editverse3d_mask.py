from pathlib import Path

import torch
import utils3d


def load_isolated_bbox_continuous(ply_path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    """Load mesh_isolated voxels.ply, return continuous bbox in [-0.5, 0.5].

    Returns:
        bbox_min, bbox_max: (3,) float32 tensors
    """
    position = utils3d.io.read_ply(str(ply_path))[0]
    p = torch.from_numpy(position).float()
    assert p.numel() > 0, "Empty isolated voxels"
    bbox_min = p.min(dim=0).values
    bbox_max = p.max(dim=0).values
    return bbox_min, bbox_max


def augment_bbox_continuous(
        bbox_min: torch.Tensor,
        bbox_max: torch.Tensor,
        scale_range: tuple[float, float] = (1.0, 1.3),
        shift_range: tuple[float, float] = (-0.1, 0.1),
        generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Random per-axis scale + shift in continuous space, clip to [-0.5, 0.5].

    shift is `shift_range` fraction of full bbox size, per-axis independent.
    Returns (new_min, new_max) as float32, both in [-0.5, 0.5].
    """
    center = (bbox_min + bbox_max) / 2
    half_size = (bbox_max - bbox_min) / 2
    full_size = half_size * 2

    scale = torch.empty(3).uniform_(*scale_range, generator=generator)
    shift = torch.empty(3).uniform_(*shift_range, generator=generator) * full_size

    new_half = half_size * scale
    new_center = center + shift

    new_min = (new_center - new_half).clamp(-0.5, 0.5)
    new_max = (new_center + new_half).clamp(-0.5, 0.5)
    return new_min, new_max


def bbox_continuous_to_int(
        bbox_min_cont: torch.Tensor,
        bbox_max_cont: torch.Tensor,
        resolution: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map continuous bbox in [-0.5, 0.5] to integer half-open [min, max) at resolution.

    Uses floor for min, ceil for max (cover-style; smallest int box that contains the
    continuous box). Guarantees max > min.
    """
    bbox_min = ((bbox_min_cont + 0.5) * resolution).floor().long().clamp(
        0, resolution - 1)
    bbox_max = ((bbox_max_cont + 0.5) * resolution).ceil().long().clamp(0, resolution)
    bbox_max = torch.maximum(bbox_max, bbox_min + 1)
    return bbox_min, bbox_max


def build_dense_mask(bbox_min, bbox_max, resolution):
    """Build (R, R, R) bool mask from int half-open bbox."""
    mask = torch.zeros(resolution, resolution, resolution, dtype=torch.bool)
    mask[bbox_min[0]:bbox_max[0], bbox_min[1]:bbox_max[1], bbox_min[2]:bbox_max[2]] = True
    return mask


def build_sparse_mask(bbox_min, bbox_max, coords):
    """Per-voxel boolean mask from int half-open bbox."""
    bbox_min = bbox_min.to(coords.device)
    bbox_max = bbox_max.to(coords.device)
    in_box = ((coords >= bbox_min[None]) & (coords < bbox_max[None])).all(dim=1)
    return in_box


def build_valid_augmented_mask(
        bbox_min,
        bbox_max,
        resolution,
        scale_range,
        shift_range,
        *,
        coords=None,
        context="",
        max_attempts=8,
):
    """Sample a coarse training mask with both edited and unedited elements."""
    if max_attempts < 1:
        raise ValueError(f"max_attempts must be positive, got {max_attempts}")

    def make_mask(lo, hi):
        lo, hi = bbox_continuous_to_int(lo, hi, resolution)
        return (build_dense_mask(lo, hi, resolution) if coords is None
                else build_sparse_mask(lo, hi, coords))

    for _ in range(max_attempts):
        aug_min, aug_max = augment_bbox_continuous(
            bbox_min, bbox_max, scale_range, shift_range)
        mask = make_mask(aug_min, aug_max)
        if mask.any() and (~mask).any():
            return mask

    # Preserve the pair with its unaugmented box when only random dilation caused the issue.
    mask = make_mask(bbox_min, bbox_max)
    if mask.any() and (~mask).any():
        return mask
    label = f" for {context}" if context else ""
    raise ValueError(
        f"cannot build a local-edit mask{label}: "
        f"masked={mask.sum().item()}, total={mask.numel()}")
