from pathlib import Path
from typing import Optional

import numpy as np
import torch

from .components import StandardDatasetBase, metadata_value_map
from .editverse3d_helpers import (
    load_branch_metadata, build_data_pairs, load_cond_image,
)
from .structured_latent import SLatVisMixin
from ..modules.editverse3d_align import align_src_to_tgt_coords
from ..modules.editverse3d_mask import (
    load_isolated_bbox_continuous, build_valid_augmented_mask,
)
from ..modules.sparse.basic import SparseTensor
from ..utils.data_utils import load_balanced_group_indices


class EditVerse3DSLatLatent(SLatVisMixin, StandardDatasetBase):
    def __init__(self,
                 roots,
                 *,
                 max_num_voxels: int = 32768,
                 normalization: Optional[dict] = None,
                 pretrained_slat_dec: str = 'microsoft/TRELLIS-image-large/ckpts/slat_dec_gs_swin8_B_64l8gs32_fp16',
                 slat_dec_path=None,
                 slat_dec_ckpt=None,
                 subset=None,
                 exclude_error=True,
                 image_size=518,
                 edit_pair='iter',
                 scale_range=(1.0, 1.3),
                 shift_range=(-0.1, 0.1),
                 resolution: int = 64):
        self.max_num_voxels = max_num_voxels
        self.normalization = normalization
        self.value_range = (0, 1)
        self.image_size = image_size
        self.scale_range = scale_range
        self.shift_range = shift_range
        self.resolution = resolution

        super().__init__(roots,
                         pretrained_slat_dec=pretrained_slat_dec,
                         slat_dec_path=slat_dec_path,
                         slat_dec_ckpt=slat_dec_ckpt,
                         subset=subset,
                         exclude_error=exclude_error)

        # Use root-qualified keys when several datasets share object names.
        num_voxels_by_key = metadata_value_map(self.instances, self.metadata, 'num_voxels')

        branch_data = {}
        for root in self.roots:
            _r, root_remain = load_branch_metadata(
                root, 'mesh_remain', ['norm|enc_slat_latent'],  # <- SLat flag
                self.exclude_error, self._stats)
            _i, root_iso = load_branch_metadata(
                root, 'mesh_isolated', ['norm|voxelized', 'renders24'],
                self.exclude_error, self._stats)
            branch_data[root] = {
                'remain': _r, 'remain_path': root_remain,
                'iso_set': set(_i['name'].str.removesuffix('.glb').tolist()),
                'iso_path': root_iso,
            }

        self.data_pairs = build_data_pairs(self.instances, branch_data, edit_pair)

        self.loads = [num_voxels_by_key[(p['root'], p['inst'])] for p in self.data_pairs]

        if self.normalization is not None:
            self.mean = torch.tensor(self.normalization['mean']).reshape(1, -1)  # (1, C)
            self.std = torch.tensor(self.normalization['std']).reshape(1, -1)

    def filter_metadata(self, metadata):
        stats = {}
        metadata = metadata[metadata['enc_slat_latent']]
        stats['With slat latents'] = len(metadata)
        metadata = metadata[metadata['num_voxels'] <= self.max_num_voxels]
        stats[f'Num voxels <= {self.max_num_voxels}'] = len(metadata)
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

        # tgt slat (merged)
        tgt = np.load(Path(root) / 'trellis' / 'renders150' / 'slat_latents' / f'{inst}.npz')
        tgt_coords = torch.tensor(tgt['coords']).int()  # (N_tgt, 3)
        tgt_feats = torch.tensor(tgt['feats']).float()  # (N_tgt, 8)
        if self.normalization is not None:
            tgt_feats = (tgt_feats - self.mean) / self.std

        # src slat (mesh_remain, norm space)
        src = np.load(Path(root_remain) / 'trellis' / 'renders150norm' / 'slat_latents' /
                      f'{remain_name}.npz')
        src_coords = torch.tensor(src['coords']).int()  # (N_src, 3)
        src_feats = torch.tensor(src['feats']).float()  # (N_src, 8)
        if self.normalization is not None:
            src_feats = (src_feats - self.mean) / self.std

        # Align src to tgt coords (zero-pad new voxels)
        cond_add_uned = align_src_to_tgt_coords(
            src_feats, src_coords, tgt_coords, self.resolution)  # (N_tgt, 8)

        # bbox + per-voxel mask (use SAME continuous bbox as SS, scaled to 64)
        bbox_min_c, bbox_max_c = load_isolated_bbox_continuous(
            Path(root_iso) / 'trellis' / 'renders150norm' / 'voxels' / f'{remain_name}.ply')
        mask_per_voxel = build_valid_augmented_mask(
            bbox_min_c, bbox_max_c, self.resolution,
            self.scale_range, self.shift_range,
            coords=tgt_coords, context=remain_name)

        # Cond image (random view from mesh_isolated/renders/24)
        cond, _ = load_cond_image(root_iso, remain_name, self.image_size)

        pack['coords'] = tgt_coords  # (N_tgt, 3)
        pack['feats'] = tgt_feats  # (N_tgt, 8)   <- x_0 / target
        pack['cond_add_uned'] = cond_add_uned  # (N_tgt, 8)   <- conditioning (aligned to tgt coords)
        pack['mask'] = mask_per_voxel.unsqueeze(1)  # (N_tgt, 1) bool
        pack['cond'] = cond
        return pack

    @staticmethod
    def collate_fn(batch, split_size=None):
        if split_size is None:
            group_idx = [list(range(len(batch)))]
        else:
            group_idx = load_balanced_group_indices(
                [b['coords'].shape[0] for b in batch], split_size)
        packs = []
        for group in group_idx:
            sub = [batch[i] for i in group]
            coords, feats, cond_add_uned, mask = [], [], [], []
            for i, b in enumerate(sub):
                n = b['coords'].shape[0]
                # batch idx column
                coords.append(torch.cat([
                    torch.full((n, 1), i, dtype=torch.int32), b['coords']
                ], dim=-1))
                feats.append(b['feats'])
                cond_add_uned.append(b['cond_add_uned'])
                mask.append(b['mask'])
            coords = torch.cat(coords)
            feats = torch.cat(feats)
            cond_add_uned = torch.cat(cond_add_uned)
            mask = torch.cat(mask)

            pack = {}
            pack['x_0'] = SparseTensor(coords=coords, feats=feats)
            pack['cond_add_uned'] = cond_add_uned  # (N_total, 8), aligned to x_0 coords
            pack['mask'] = mask  # (N_total, 1) bool, aligned to x_0 coords

            pack['cond'] = torch.stack([b['cond'] for b in sub])

            packs.append(pack)
        return packs[0] if split_size is None else packs
