"""Shared SS decoder loading and latent-to-occupancy conversion."""

from pathlib import Path
import torch
from trellis.pretrained import TRELLIS_CKPT_ROOT

DEFAULT_CKPT_ROOT = Path(TRELLIS_CKPT_ROOT)


def load_ss_decoder(ckpt_root=None):
    from trellis import models
    root = DEFAULT_CKPT_ROOT if ckpt_root is None else str(ckpt_root).rstrip('/\\')
    return models.from_pretrained(f'{root}/ss_dec_conv3d_16l8_fp16').cuda().eval()


@torch.no_grad()
def coords_from_ss_latent(z_s, ss_decoder):
    """SS latent -> batched occupancy coords, using the NATIVE TRELLIS recipe.

    Mirrors the upstream TRELLIS image pipeline's sparse-structure decode:
        coords = torch.argwhere(decoder(z_s) > 0)[:, [0, 2, 3, 4]].int()
    Returns (coords [N,4] with leading batch col, occupancy logits [B,1,64,64,64]).
    z_s may be [8,16,16,16] or [1,8,16,16,16]; it is unsqueezed to a batch of 1 if needed.
    """
    if z_s.dim() == 4:
        z_s = z_s.unsqueeze(0)
    occupancy = ss_decoder(z_s)
    coords = torch.argwhere(occupancy > 0)[:, [0, 2, 3, 4]].int()
    return coords, occupancy
