import copy
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from easydict import EasyDict as edict
from torch.utils.data import DataLoader

from .editverse3d_loss import region_aware_flow_loss
from .flow_matching import FlowMatchingCFGTrainer
from .mixins.image_conditioned import ImageConditionedMixin
from ...utils.general_utils import dict_reduce


class EditVerse3DFlowMatchingTrainer(ImageConditionedMixin, FlowMatchingCFGTrainer):
    def __init__(self, *args, loss_scheme: str = "dynamic", tau: float = 0.8, **kwargs):
        super().__init__(*args, **kwargs)
        assert loss_scheme in ["mse", "mask", "hard", "dynamic"], f"Invalid loss scheme: {loss_scheme}"
        self.loss_scheme = loss_scheme
        self.tau = tau

    def _compute_region_aware_loss(self, pred, target, mask):
        return region_aware_flow_loss(
            pred, target, mask, self.loss_scheme, self.tau)

    def training_losses(
            self,
            x_0: torch.Tensor,  # (B, 8, 16, 16, 16)
            cond_add_uned: torch.Tensor,  # (B, 8, 16, 16, 16)
            mask: torch.Tensor,  # (B, 1, 16, 16, 16) bool
            cond=None,  # (B, 3, 518, 518) RGB image
            **kwargs,
    ) -> Tuple[Dict, Dict]:

        noise = torch.randn_like(x_0)
        t = self.sample_t(x_0.shape[0]).to(x_0.device).float()
        x_t = self.diffuse(x_0, t, noise=noise)

        cond = self.get_cond(cond, **kwargs)

        mask_f = mask.float()
        concat_input = torch.cat([x_t, cond_add_uned, mask_f], dim=1)  # (B, 17, 16, 16, 16)

        pred = self.training_models['denoiser'](concat_input, t * 1000, cond)
        target = self.get_v(x_0, noise, t)

        terms = edict()
        terms["region_loss"] = self._compute_region_aware_loss(pred, target, mask_f)
        terms["loss"] = terms["region_loss"]

        mse_per_instance = np.array([F.mse_loss(pred[i], target[i]).item() for i in range(x_0.shape[0])])
        time_bin = np.digitize(t.cpu().numpy(), np.linspace(0, 1, 11)) - 1
        for i in range(10):
            if (time_bin == i).sum() != 0:
                terms[f"bin_{i}"] = {"mse": mse_per_instance[time_bin == i].mean()}

        return terms, {}

    @torch.no_grad()
    def run_snapshot(
            self,
            num_samples: int,
            batch_size: int,
            verbose: bool = False,
    ) -> Dict:
        dataloader = DataLoader(
            copy.deepcopy(self.dataset),
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            collate_fn=self.dataset.collate_fn if hasattr(self.dataset, 'collate_fn') else None,
        )

        sampler = self.get_sampler()
        sample_gt = []
        sample = []
        cond_vis = []
        for i in range(0, num_samples, batch_size):
            batch = min(batch_size, num_samples - i)
            data = next(iter(dataloader))
            data = {k: v[:batch].cuda() if isinstance(v, torch.Tensor) else v[:batch] for k, v in data.items()}

            x_0 = data['x_0']
            cond_add_uned = data['cond_add_uned']
            mask = data['mask'].float()
            cond = data['cond']

            noise = torch.randn_like(x_0)
            sample_gt.append(x_0)
            cond_vis.append(self.vis_cond(**data))

            cond = self.encode_image(cond)
            neg_cond = torch.zeros_like(cond)

            denoiser = self.models['denoiser']

            def model_fn(x_t, t, cond_arg, **kw):
                concat_input = torch.cat([x_t, cond_add_uned, mask], dim=1)
                return denoiser(concat_input, t, cond_arg, **kw)

            res = sampler.sample(
                model_fn,
                noise=noise,
                cond=cond,
                neg_cond=neg_cond,
                steps=50, cfg_strength=3.0, verbose=verbose,
            )
            sample.append(res.samples)

        sample_gt = torch.cat(sample_gt, dim=0)
        sample = torch.cat(sample, dim=0)
        sample_dict = {
            'sample_gt': {'value': sample_gt, 'type': 'sample'},
            'sample': {'value': sample, 'type': 'sample'},
        }
        sample_dict.update(dict_reduce(cond_vis, None, {
            'value': lambda x: torch.cat(x, dim=0),
            'type': lambda x: x[0],
        }))

        return sample_dict
