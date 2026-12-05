"""Sparse-structure (SS) flow-matching trainer over all parts of an object (rest-state generation)."""
from typing import *
import copy
import functools
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from easydict import EasyDict as edict

from ...utils.general_utils import dict_reduce
from .flow_matching import ImageConditionedFlowMatchingCFGTrainer


class PartSSTrainer(ImageConditionedFlowMatchingCFGTrainer):
    """
    Phase-1 SS trainer: image-conditioned flow matching with CFG over all parts of an object, for models.PartSSFlowModel
    on datasets.PartSSDataset (whose collate packs objects with the same part count into micro-batches). One timestep is
    sampled per object and shared by its parts, image CFG dropout is per object, and the loss is the plain flow-matching
    MSE over all parts.

    Args:
        as ImageConditionedFlowMatchingCFGTrainer.
    """
    def get_collate_fn(self):
        """The dataset collate packs the batch into a list of same-K micro-batches (gradient accumulation)."""
        return functools.partial(self.dataset.collate_fn, split_size=self.batch_split)

    def training_losses(self, x_0, cond=None, part_mask=None, num_parts=None,
                        part_instances=None, **kwargs):
        K = int(num_parts)
        P = x_0.shape[0]
        B = P // K
        noise = torch.randn_like(x_0)
        t = self.sample_t(B).to(x_0.device).float().repeat_interleave(K, dim=0)   # (P,), one t per object
        x_t = self.diffuse(x_0, t, noise=noise)
        cond = self.get_cond(cond, **kwargs)                                       # (B, N, C)
        pred = self.training_models['denoiser'](x_t, t * 1000, cond, part_mask=part_mask,
                                                num_parts=K, **kwargs)
        assert pred.shape == noise.shape == x_0.shape
        target = self.get_v(x_0, noise, t)
        terms = edict()
        terms["mse"] = F.mse_loss(pred, target)
        terms["loss"] = terms["mse"]
        mse_per_part = np.array([F.mse_loss(pred[i], target[i]).item() for i in range(P)])
        time_bin = np.digitize(t.cpu().numpy(), np.linspace(0, 1, 11)) - 1
        for i in range(10):
            if (time_bin == i).sum() != 0:
                terms[f"bin_{i}"] = {"mse": mse_per_part[time_bin == i].mean()}
        return terms, {}

    def _snapshot_drop_keys(self) -> Tuple[str, ...]:
        """Batch keys the sampler does not take: the instance ids and the dataset's extra per-object / per-slot keys."""
        return ('part_instances',) + tuple(getattr(self.dataset, 'OBJECT_KEYS', ())) \
            + tuple(getattr(self.dataset, 'SLOT_KEYS', ()))

    @torch.no_grad()
    def run_snapshot(self, num_samples, batch_size, verbose=False):
        """
        Plain generation from the photo. Each same-K micro-batch is sampled whole (x_0 / part_mask are per part, cond is
        per object), and the result is trimmed to exactly num_samples parts, because snapshot() gathers equally shaped
        tensors from every rank.
        """
        dataloader = DataLoader(
            copy.deepcopy(self.dataset), batch_size=batch_size, shuffle=True, num_workers=0,
            collate_fn=functools.partial(self.dataset.collate_fn, split_size=1),
        )
        drop = self._snapshot_drop_keys()
        sampler = self.get_sampler()
        sample_gt, sample, cond_vis = [], [], []
        n = 0
        while n < num_samples:
            for data in next(iter(dataloader)):
                K = int(data['num_parts'])
                data = {k: (v.cuda() if isinstance(v, torch.Tensor) else v) for k, v in data.items() if k not in drop}
                x_0 = data.pop('x_0')
                noise = torch.randn_like(x_0)
                sample_gt.append(x_0)
                vis = self.vis_cond(cond=data['cond'])
                vis['image']['value'] = vis['image']['value'].repeat_interleave(K, dim=0)   # one row per part
                cond_vis.append(vis)
                args = self.get_inference_cond(**data)
                res = sampler.sample(self.models['denoiser'], noise=noise, **args,
                                     steps=50, cfg_strength=3.0, verbose=verbose)
                sample.append(res.samples)
                n += x_0.shape[0]
                if n >= num_samples:
                    break
        sample_gt = torch.cat(sample_gt, dim=0)[:num_samples]
        sample = torch.cat(sample, dim=0)[:num_samples]
        sample_dict = {
            'sample_gt': {'value': sample_gt, 'type': 'sample'},
            'sample': {'value': sample, 'type': 'sample'},
        }
        sample_dict.update(dict_reduce(cond_vis, None, {
            'value': lambda x: torch.cat(x, dim=0)[:num_samples],
            'type': lambda x: x[0],
        }))
        return sample_dict
