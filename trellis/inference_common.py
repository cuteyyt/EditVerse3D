"""Shared model loading, sampling and latent I/O for single-object editing."""

import json
from pathlib import Path

import numpy as np
import torch
from torchvision import transforms

from data_pipeline.runtime import atomic_savez_compressed
from trellis.pretrained import TRELLIS_CKPT_ROOT, load_pipeline_config

TRELLIS_CKPT = Path(TRELLIS_CKPT_ROOT)

PIPELINE_SAMPLER_PARAMS = {
    'steps': 25,
    'cfg_strength': 5.0,
    'cfg_interval': (0.5, 1.0),
    'rescale_t': 3.0,
}


def sampler_params():
    """Sampler params (matching pipeline.json)."""
    return dict(PIPELINE_SAMPLER_PARAMS)


def load_dinov2():
    """Load the DINOv2 image conditioner + its normalization transform (matches pipeline.json)."""
    dinov2 = torch.hub.load('facebookresearch/dinov2:main', 'dinov2_vitl14_reg', pretrained=True).cuda().eval()
    dinov2_transform = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    return dinov2, dinov2_transform


def make_sampler():
    """The FlowEulerGuidanceIntervalSampler used for BOTH SS and SLat (matches pipeline.json)."""
    from trellis.pipelines import samplers
    return samplers.FlowEulerGuidanceIntervalSampler(sigma_min=1e-5)


def load_slat_normalization():
    """The slat_normalization dict from pipeline.json -> denormalizes the SLat OUTPUT for decode."""
    return load_pipeline_config(TRELLIS_CKPT.parent)['args']['slat_normalization']


def ckpt_suffix(step, ema):
    """Checkpoint filename suffix: '_ema0.9999_step0050000' or '_step0050000'."""
    return f'_ema0.9999_step{step:07d}' if ema else f'_step{step:07d}'


def load_denoiser(config_path, ckpt_dir, step, ema, slat_normalization=None):
    """Load a configured denoiser after checking its inference normalization."""
    from trellis import models

    with open(config_path) as handle:
        config = json.load(handle)
    normalization = config['dataset']['args'].get('normalization')
    if slat_normalization is None:
        assert normalization is None, "SS inference requires raw signals and a normalization-free config"
    else:
        assert normalization is not None and \
            np.allclose(normalization['mean'], slat_normalization['mean']) and \
            np.allclose(normalization['std'], slat_normalization['std']), \
            "SLat config normalization must match pipeline.json slat_normalization"
    model_config = config['models']['denoiser']
    model = getattr(models, model_config['name'])(**model_config['args']).cuda()
    checkpoint = Path(ckpt_dir) / 'ckpts' / f'denoiser{ckpt_suffix(step, ema)}.pt'
    state = torch.load(str(checkpoint), map_location='cuda', weights_only=True)
    model.load_state_dict(state)
    return model.eval()


def save_ss_latent(out_dir, z_s):
    """Stage-1a sole product: the raw SS latent. Caller ensures out_dir exists."""
    atomic_savez_compressed(Path(out_dir) / 'ss_latent.npz', mean=z_s.cpu().numpy())


def save_slat_latent(out_dir, slat):
    """Stage-1b sole product: the DENORMALIZED SLat latent (feats + xyz coords)."""
    atomic_savez_compressed(
        Path(out_dir) / 'slat_latent.npz',
        feats=slat.feats.cpu().numpy().astype(np.float32),
        coords=slat.coords[:, 1:].cpu().numpy().astype(np.uint8))


def make_slat_noise(coords, in_channels):
    """Gaussian SparseTensor noise on the given occupancy coords [N,4]."""
    from trellis.modules import sparse as sp
    return sp.SparseTensor(
        feats=torch.randn(coords.shape[0], in_channels).cuda(), coords=coords)


def _slat_stats(slat_normalization, device):
    """Return broadcastable canonical SLat channel statistics on ``device``."""
    std = torch.tensor(slat_normalization['std'])[None].to(device)
    mean = torch.tensor(slat_normalization['mean'])[None].to(device)
    if mean.shape != std.shape or mean.ndim != 2 or mean.shape[0] != 1:
        raise ValueError(
            f"invalid SLat normalization shapes: mean={tuple(mean.shape)} std={tuple(std.shape)}")
    if not torch.all(std > 0):
        raise ValueError("SLat normalization std must be strictly positive")
    return mean, std


def normalize_slat(slat, slat_normalization):
    """Normalize a raw SLat tensor/sparse tensor with the canonical channel statistics."""
    mean, std = _slat_stats(slat_normalization, slat.device)
    return (slat - mean) / std


def denormalize_slat(slat, slat_normalization):
    """Restore raw SLat features with slat * std + mean before saving or decoding."""
    mean, std = _slat_stats(slat_normalization, slat.device)
    return slat * std + mean
