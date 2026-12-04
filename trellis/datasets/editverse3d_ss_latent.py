from pathlib import Path
from typing import *

import numpy as np
import torch

from .components import StandardDatasetBase
from .editverse3d_helpers import (
    load_branch_metadata, build_data_pairs, load_cond_image,
)
from .sparse_structure_latent import SparseStructureLatentVisMixin
from ..modules.editverse3d_mask import (
    load_isolated_bbox_continuous,
    build_valid_augmented_mask,
)


class EditVerse3DSparseStructureLatent(SparseStructureLatentVisMixin, StandardDatasetBase):
    """
    Sparse structure latent dataset

    Args:
        roots (str): path to the dataset
        normalization (dict): normalization stats
        pretrained_ss_dec (str): name of the pretrained sparse structure decoder
        ss_dec_path (str): path to the sparse structure decoder, if given, will override the pretrained_ss_dec
        ss_dec_ckpt (str): name of the sparse structure decoder checkpoint
    """

    def __init__(self,
                 roots: str,
                 *,
                 normalization: Optional[dict] = None,
                 pretrained_ss_dec: str = 'microsoft/TRELLIS-image-large/ckpts/ss_dec_conv3d_16l8_fp16',
                 ss_dec_path: Optional[str] = None,
                 ss_dec_ckpt: Optional[str] = None,
                 subset: Optional[int] = None,
                 exclude_error: bool = True,
                 image_size: int = 518,
                 edit_pair: str = "iter",
                 scale_range: tuple[float, float] = (1.0, 1.3),
                 shift_range: tuple[float, float] = (-0.1, 0.1),
                 ):
        self.normalization = normalization
        self.value_range = (0, 1)

        self.image_size = image_size
        self.scale_range = scale_range
        self.shift_range = shift_range

        super().__init__(
            roots,
            pretrained_ss_dec=pretrained_ss_dec,
            ss_dec_path=ss_dec_path,
            ss_dec_ckpt=ss_dec_ckpt,
            subset=subset,
            exclude_error=exclude_error
        )

        branch_data = {}
        for root in self.roots:
            _df_remain, root_remain = load_branch_metadata(
                root, 'mesh_remain', ['norm|enc_ss_latent'],
                self.exclude_error, self._stats)
            _df_isolated, root_iso = load_branch_metadata(
                root, 'mesh_isolated', ['norm|voxelized', 'renders24'],
                self.exclude_error, self._stats)
            branch_data[root] = {
                'remain': _df_remain, 'remain_path': root_remain,
                'iso_set': set(_df_isolated['name'].str.removesuffix('.glb').tolist()),
                'iso_path': root_iso,
            }

        self.data_pairs = build_data_pairs(self.instances, branch_data, edit_pair)

        if self.normalization is not None:
            self.mean = torch.tensor(self.normalization['mean']).reshape(-1, 1, 1, 1)
            self.std = torch.tensor(self.normalization['std']).reshape(-1, 1, 1, 1)

    def filter_metadata(self, metadata):
        stats = {}
        metadata = metadata[metadata[f'enc_ss_latent']]
        stats['With ss latents'] = len(metadata)

        return metadata, stats

    def __len__(self):
        return len(self.data_pairs)

    def __str__(self):
        lines = [self.__class__.__name__, f'  - Total data pairs: {len(self.data_pairs)}',
                 f'  - Sources:']
        for key, stats in self._stats.items():
            lines.append(f'    - {key}:')
            for k, v in stats.items():
                lines.append(f'      - {k}: {v}')
        return '\n'.join(lines)

    def __getitem__(self, index):
        return self._getitem_with_retry(lambda i: self.get_instance(**self.data_pairs[i]), index)

    def get_instance(self, root, root_iso, root_remain, inst, remain_name):
        pack = {}

        latent = np.load(Path(root) / 'trellis' / 'renders150' / 'ss_latents' / f'{inst}.npz')
        z = torch.tensor(latent['mean']).float()
        if self.normalization is not None:
            z = (z - self.mean) / self.std
        pack["x_0"] = z

        pack["cond"], _ = load_cond_image(root_iso, remain_name, self.image_size)

        latent_src = np.load(Path(root_remain) / 'trellis' / 'renders150norm' / 'ss_latents' / f'{remain_name}.npz')
        z_src = torch.tensor(latent_src['mean']).float()
        if self.normalization is not None:
            z_src = (z_src - self.mean) / self.std
        pack["cond_add_uned"] = z_src

        bbox_min_c, bbox_max_c = load_isolated_bbox_continuous(
            Path(root_iso) / 'trellis' / 'renders150norm' / 'voxels' / f'{remain_name}.ply')
        mask = build_valid_augmented_mask(
            bbox_min_c, bbox_max_c, 16, self.scale_range, self.shift_range,
            context=remain_name).unsqueeze(0)
        pack["mask"] = mask

        return pack  # [x_0 (8), cond_add_uned (8), mask (1)]
