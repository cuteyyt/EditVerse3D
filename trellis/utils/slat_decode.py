"""Shared SLat decoder and latent loading for preview and GLB export."""

from pathlib import Path

import numpy as np
import torch

from trellis import models
from trellis.pretrained import TRELLIS_CKPT_ROOT
from trellis.modules import sparse as sp

TRELLIS_CKPT = Path(TRELLIS_CKPT_ROOT)


def load_slat_decoder(kind):
    names = {'gaussian': 'slat_dec_gs_swin8_B_64l8gs32_fp16',
             'mesh': 'slat_dec_mesh_swin8_B_64l8m256c_fp16'}
    return models.from_pretrained(f'{TRELLIS_CKPT}/{names[kind]}').cuda().eval()


def load_slat_sparse(npz_path):
    """Load decoder-space features and XYZ coordinates as one SparseTensor."""
    data = np.load(str(npz_path))
    feats = torch.from_numpy(data['feats']).float().cuda()
    coords = torch.from_numpy(data['coords']).int().cuda()
    coords = torch.cat([torch.zeros(coords.shape[0], 1, dtype=torch.int32, device=coords.device), coords], dim=1)
    st = sp.SparseTensor(feats=feats, coords=coords)
    st._shape = torch.Size([1, feats.shape[1]])
    st.register_spatial_cache('layout', [slice(0, feats.shape[0])])
    return st
