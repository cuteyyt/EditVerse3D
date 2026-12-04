import copy
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from easydict import EasyDict as edict
from torch.utils.data import DataLoader

from .editverse3d_loss import region_aware_flow_loss
from .mixins.image_conditioned import ImageConditionedMixin
from .sparse_flow_matching import SparseFlowMatchingCFGTrainer
from ...modules import sparse as sp
from ...utils.general_utils import dict_reduce


class EditVerse3DSparseFlowMatchingTrainer(ImageConditionedMixin, SparseFlowMatchingCFGTrainer):
    def __init__(self, *args, loss_scheme: str = 'dynamic', tau: float = 0.8, **kwargs):
        super().__init__(*args, **kwargs)
        assert loss_scheme in ('mse', 'mask', 'hard', 'dynamic')
        self.loss_scheme = loss_scheme
        self.tau = tau

    def _compute_region_aware_loss(self, pred_feats, target_feats, mask):
        return region_aware_flow_loss(
            pred_feats, target_feats, mask, self.loss_scheme, self.tau)

    def training_losses(
            self,
            x_0: sp.SparseTensor,  # tgt SparseTensor (feats=tgt_feats, coords with batch index, layout)
            cond_add_uned: torch.Tensor,  # (N_total, 8), aligned to x_0 coords
            mask: torch.Tensor,  # (N_total, 1) bool, aligned to x_0 coords
            cond=None,
            **kwargs,

    ) -> Tuple[Dict, Dict]:

        noise = x_0.replace(torch.randn_like(x_0.feats))
        t = self.sample_t(x_0.shape[0]).to(x_0.device).float()
        x_t = self.diffuse(x_0, t, noise=noise)
        cond = self.get_cond(cond, **kwargs)

        # Per-voxel concat: [x_t (8), cond_add_uned (8), mask (1)] = 17  <- SAME contract as SS
        mask_f = mask.float()
        concat_feats = torch.cat([x_t.feats, cond_add_uned, mask_f], dim=1)
        concat_input = x_t.replace(concat_feats)

        pred = self.training_models['denoiser'](concat_input, t * 1000, cond)
        target = self.get_v(x_0, noise, t)

        terms = edict()
        terms["region_loss"] = self._compute_region_aware_loss(pred.feats, target.feats, mask_f)
        terms["loss"] = terms["region_loss"]

        # Per-instance time-bin logging follows the sparse flow-matching trainer.
        mse_per_instance = np.array([
            F.mse_loss(pred.feats[x_0.layout[i]], target.feats[x_0.layout[i]]).item()
            for i in range(x_0.shape[0])
        ])
        time_bin = np.digitize(t.cpu().numpy(), np.linspace(0, 1, 11)) - 1
        for i in range(10):
            if (time_bin == i).sum() != 0:
                terms[f"bin_{i}"] = {"mse": mse_per_instance[time_bin == i].mean()}

        return terms, {}

    @torch.no_grad()
    def run_snapshot(self, num_samples, batch_size, verbose=False) -> Dict:
        dataloader = DataLoader(
            copy.deepcopy(self.dataset),
            batch_size=batch_size, shuffle=True, num_workers=0,
            collate_fn=self.dataset.collate_fn if hasattr(self.dataset, 'collate_fn') else None,
        )
        sampler = self.get_sampler()
        sample_gt, sample, cond_vis = [], [], []

        for i in range(0, num_samples, batch_size):
            data = next(iter(dataloader))
            # Keep whole groups: source features and masks are indexed by voxel,
            # not by sample. The shared distributed snapshot trims gathered images.
            data = {k: (v.cuda() if hasattr(v, 'cuda') else v) for k, v in data.items()}

            x_0 = data['x_0']  # SparseTensor
            cond_add_uned = data['cond_add_uned']  # (N_total, 8)
            mask_f = data['mask'].float()  # (N_total, 1)

            noise = x_0.replace(torch.randn_like(x_0.feats))
            sample_gt.append(x_0)
            cond_vis.append(self.vis_cond(**data))

            cond = self.encode_image(data['cond'])
            neg_cond = torch.zeros_like(cond)

            denoiser = self.models['denoiser']

            def model_fn(x_t, t, cond_arg, **kw):
                # x_t.coords are fixed across all denoising steps,
                # so cond_add_uned + mask_f stay valid by reference.
                concat_feats = torch.cat([x_t.feats, cond_add_uned, mask_f], dim=1)
                return denoiser(x_t.replace(concat_feats), t, cond_arg, **kw)

            res = sampler.sample(
                model_fn, noise=noise, cond=cond, neg_cond=neg_cond,
                steps=50, cfg_strength=3.0, verbose=verbose,
            )
            sample.append(res.samples)

        sample_gt = sp.sparse_cat(sample_gt)
        sample = sp.sparse_cat(sample)
        out = {
            'sample_gt': {'value': sample_gt, 'type': 'sample'},
            'sample': {'value': sample, 'type': 'sample'},
        }
        out.update(dict_reduce(cond_vis, None, {
            'value': lambda x: torch.cat(x, dim=0),
            'type': lambda x: x[0],
        }))
        return out
