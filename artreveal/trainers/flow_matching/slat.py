"""Structured-latent (SLat) flow-matching trainers: the part SLat denoiser and the articulation head trained jointly."""
from typing import *
import copy
import numpy as np
import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch.utils.data import DataLoader, Subset
from easydict import EasyDict as edict

from ...modules import sparse as sp
from ...utils.general_utils import dict_reduce
from ...models.slat_flow import drop_first_entries, split_parts
from ...models.articulation_head import articulation_loss, snap_origin_to_aabb, rotational_mask
from ..utils import tolerant_state_dict
from .sparse_flow_matching import ImageConditionedSparseFlowMatchingCFGTrainer


PART_TARGET_KEYS = ('joint', 'label', 'origin', 'dir', 'art_range', 'movable')


class ArticulationLossMixin:
    """
    Joint SLat-denoiser + articulation-head training, mixed in front of an image-conditioned sparse CFG trainer.

    models = {'denoiser': part SLat flow model, 'articulation_head': articulation head}.

    LoRA: the denoiser's finetune checkpoint is loaded into the plain model first (a checkpoint saved with adapters is
    merged into plain weights), then the attention projections LORA_TARGETS get rank-LORA_RANK adapters and every other
    denoiser parameter is frozen except those whose name contains one of LORA_EXTRA_TRAINABLE. The denoiser is removed
    from finetune_ckpt so the base class does not load it again; the head trains fully.

    Articulation evaluation every i_eval_articulation steps (0 = off), on all ranks (each takes a disjoint slice; no
    collectives except one all_reduce of the sums): the head on the denoiser's tokens at t = EVAL_T over two passes of
    the training objects, in dataset order (logged as val_*) and in a fixed random order (train_*). Logged: joint-type
    accuracy, AABB-snapped origin L2, axis angle (deg), range L2 on movable parts.

    Args:
        i_eval_articulation (int): articulation evaluation interval, 0 = off.
        other args: as the image-conditioned sparse CFG trainer.
    """
    LORA_RANK = 16
    LORA_ALPHA = 32.0
    LORA_TARGETS = ('to_qkv', 'to_q', 'to_kv', 'to_out')
    LORA_EXTRA_TRAINABLE = ('mask_emb',)        # new zero-initialized modules that train fully next to the adapters
    SNAPSHOT_DROP = ('part_instances',)         # batch keys besides the part targets the sampler does not take
    EVAL_T = 0.5
    EVAL_BATCH = 8
    # The widest sparse convolution (the 2048-channel skip concatenation at 64^3, fp16) hits spconv's int32 indexing
    # limit at 524,288 tokens per forward; evaluation micro-batches are bounded by tokens instead of objects.
    EVAL_TOKEN_BUDGET = 1 << 17

    def __init__(self, *args, i_eval_articulation: int = 0, **kwargs):
        self.i_eval_articulation = i_eval_articulation
        self._artic_eval_loaders = None
        models = kwargs.get('models') if 'models' in kwargs else (args[0] if args else None)
        self._setup_lora(models, kwargs)
        super().__init__(*args, **kwargs)

    # ------------------------------------------------------------------ LoRA
    def _setup_lora(self, models: dict, kwargs: dict):
        from ...utils.lora import apply_lora, merge_state_dict
        fc = dict(kwargs.get('finetune_ckpt') or {})
        if 'denoiser' in fc:
            sd = merge_state_dict(torch.load(fc.pop('denoiser'), map_location='cpu', weights_only=True))
            sd, reset, _ = tolerant_state_dict(models['denoiser'], sd, 'denoiser')
            # every projection the adapters sit on must come from the checkpoint, or the adapters train on random
            # attention; parameters outside the targets (e.g. a zero-initialized embedding) may be new
            tgt = self.LORA_TARGETS
            bad = [n for n in reset if any(f'.{t}.' in n or n.endswith(f'.{t}.weight') or n.endswith(f'.{t}.bias') for t in tgt)]
            if bad:
                raise RuntimeError(f"[lora] finetune init left {len(bad)} LoRA-target parameters at fresh init (e.g. {bad[:3]}); "
                                   f"the adapters would train on random attention. Check the checkpoint's key layout.")
            if reset:
                print(f'[lora] {len(reset)} non-target parameters not in the init (kept fresh): {reset[:4]}')
            models['denoiser'].load_state_dict(sd)
            print('[lora] loaded the denoiser finetune weights before wrapping')
        kwargs['finetune_ckpt'] = fc or None
        apply_lora(models['denoiser'], r=self.LORA_RANK, alpha=self.LORA_ALPHA, targets=self.LORA_TARGETS,
                   freeze_rest=True)
        n_unfrozen = 0
        for n_, p_ in models['denoiser'].named_parameters():
            if any(k in n_ for k in self.LORA_EXTRA_TRAINABLE):
                p_.requires_grad_(True); n_unfrozen += p_.numel()
        if n_unfrozen:
            print(f'[lora] {self.LORA_EXTRA_TRAINABLE} kept trainable ({n_unfrozen} params)')

    # ------------------------------------------------------------------ training
    @staticmethod
    def _head_inputs(body: sp.SparseTensor, x_0: sp.SparseTensor, part_layouts):
        """Bottleneck tokens and x_0 in the part regime, whole-object entries removed: one entry per real part."""
        return drop_first_entries(body, part_layouts), split_parts(x_0, part_layouts, drop_first=True)

    def run_step(self, data_list):
        step_log = super().run_step(data_list)
        if self.i_eval_articulation > 0 and (self.step + 1) % self.i_eval_articulation == 0:
            m = self._articulation_eval()
            step_log.setdefault('eval', {}).update(m)
            if self.is_master:
                print(f"[artic-eval step {self.step + 1}] "
                      + "  ".join(f"{k} {v:.4f}" for k, v in m.items()), flush=True)
        return step_log

    def training_losses(self, x_0, cond=None, part_layouts=None, part_instances=None,
                        joint=None, label=None, origin=None, dir=None,
                        art_range=None, movable=None, part_masks=None, **kwargs):
        noise = x_0.replace(torch.randn_like(x_0.feats))
        t = self.sample_t(x_0.shape[0]).to(x_0.device).float()
        x_t = self.diffuse(x_0, t, noise=noise)
        cond = self.get_cond(cond, **kwargs)
        pred, body = self.training_models['denoiser'](x_t, t * 1000, cond, return_features=True,
                                                      part_layouts=part_layouts, **kwargs, part_masks=part_masks)
        terms = edict()
        target = self.get_v(x_0, noise, t)
        terms['fm'] = F.mse_loss(pred.feats, target.feats)
        body_parts, _ = self._head_inputs(body, x_0, part_layouts)
        tgt = {'joint': joint, 'label': label, 'origin': origin,
               'dir': dir, 'range': art_range, 'movable': movable}
        l_art, art_terms = articulation_loss(self.training_models['articulation_head'](body_parts), tgt)
        terms['art'] = l_art
        for k, v in art_terms.items():
            terms[f'art_{k}'] = v
        terms['loss'] = terms['fm'] + l_art
        return terms, {}

    # ------------------------------------------------------------------ articulation evaluation
    def _artic_eval_collate(self, ds):
        """Collate into token-bounded micro-batches (always a list), see EVAL_TOKEN_BUDGET."""
        def collate(batch):
            n = sum(b['coords'].shape[0] for b in batch)
            return ds.collate_fn(batch, split_size=max(1, int(np.ceil(n / self.EVAL_TOKEN_BUDGET))))
        return collate

    def _build_artic_eval_loaders(self):
        ds = self.dataset
        args, kw = ds._ctor
        loaders = {}

        def _shard(d):                                      # disjoint rank::world_size slices, union = full set
            return Subset(d, list(range(self.rank, len(d), self.world_size))) if self.world_size > 1 else d

        # main-process loading: the passes are rare and short
        val_ds = type(ds)(*args, **kw)
        if len(val_ds) > 0:
            loaders['val'] = DataLoader(_shard(val_ds), batch_size=self.EVAL_BATCH, shuffle=False,
                                        num_workers=0, collate_fn=self._artic_eval_collate(val_ds))
        g = torch.Generator().manual_seed(0)                # fixed order of the second pass
        n = min(len(val_ds) if len(val_ds) else 256, len(ds))
        idx = torch.randperm(len(ds), generator=g)[:n].tolist()
        loaders['train'] = DataLoader(_shard(Subset(ds, idx)), batch_size=self.EVAL_BATCH, shuffle=False,
                                      num_workers=0, collate_fn=self._artic_eval_collate(ds))
        self._artic_eval_loaders = loaders

    @torch.no_grad()
    def _articulation_eval(self):
        if self._artic_eval_loaders is None:
            self._build_artic_eval_loaders()
        den, head = self.models['denoiser'], self.models['articulation_head']
        den_was, head_was = den.training, head.training
        den.eval(); head.eval()
        out = {}
        for tag, loader in self._artic_eval_loaders.items():
            for k, v in self._artic_eval_one(den, head, loader).items():
                out[f'{tag}_{k}'] = v
        if den_was: den.train()
        if head_was: head.train()
        return out

    @torch.no_grad()
    def _artic_batch(self, den, head, b):
        """-> (head predictions over the real parts of the micro-batch, part-regime x_0)."""
        x_0 = b['x_0'].cuda(); pl = b['part_layouts']
        pm = b['part_masks'].cuda()
        cond = self.encode_image(b['cond'].cuda())         # no CFG dropout
        B = x_0.shape[0]
        t = torch.full((B,), self.EVAL_T, device=x_0.device)
        x_t = self.diffuse(x_0, t, noise=x_0.replace(torch.randn_like(x_0.feats)))
        _, body = den(x_t, t * 1000, cond, part_layouts=pl, return_features=True, part_masks=pm)
        body_parts, x_parts = self._head_inputs(body, x_0, pl)
        return head(body_parts), x_parts

    @staticmethod
    def _accumulate(pred, b, x_parts, acc):
        """acc = [n_parts, n_joint_correct, n_movable, origin_l2, dir_deg, range_l2]"""
        tj = b['joint'].cuda(); to = b['origin'].cuda(); td = b['dir'].cuda()
        tr = b['art_range'].cuda(); mov = b['movable'].cuda().bool()
        acc[0] += tj.shape[0]
        acc[1] += (pred['joint'].argmax(-1) == tj).sum().item()
        if mov.any():
            m = mov
            snapped = snap_origin_to_aabb(pred['origin'], x_parts, rotational_mask(tj) & m)
            acc[3] += (snapped[m] - to[m]).pow(2).sum(-1).sqrt().sum().item()
            cos = (pred['dir'][m] * td[m]).sum(-1).clamp(-1, 1)
            acc[4] += torch.rad2deg(torch.arccos(cos)).sum().item()
            acc[5] += (pred['range'][m] - tr[m]).pow(2).sum(-1).sqrt().sum().item()
            acc[2] += m.sum().item()

    def _reduce_acc(self, acc, prefix=''):
        if self.world_size > 1:
            t = torch.tensor(acc, dtype=torch.float64, device='cuda')
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
            acc = t.tolist()
        n, nj, nmov, o, ang, r = acc
        d = max(nmov, 1.0)
        return {f'{prefix}joint_acc': nj / max(n, 1), f'{prefix}origin_l2': o / d,
                f'{prefix}dir_deg': ang / d, f'{prefix}range_l2': r / d}

    @torch.no_grad()
    def _artic_eval_one(self, den, head, loader):
        acc = [0, 0, 0.0, 0.0, 0.0, 0.0]
        for packs in loader:
            for b in packs:
                pred, x_parts = self._artic_batch(den, head, b)
                self._accumulate(pred, b, x_parts, acc)
        return self._reduce_acc(acc)

    # ------------------------------------------------------------------ snapshots
    def snapshot(self, suffix=None, num_samples=16, batch_size=2, verbose=False):
        # a sample is a whole object (all its parts), so fewer samples than the per-shape default
        return super().snapshot(suffix=suffix, num_samples=num_samples,
                                batch_size=batch_size, verbose=verbose)

    @torch.no_grad()
    def run_snapshot(self, num_samples, batch_size, verbose=False):
        """Plain generation from the photo on the ground-truth coordinates; the part targets and the dataset's extra
        keys are removed from the batch first, since the denoiser does not take them."""
        drop = PART_TARGET_KEYS + self.SNAPSHOT_DROP
        dataloader = DataLoader(
            copy.deepcopy(self.dataset), batch_size=batch_size, shuffle=True, num_workers=0,
            collate_fn=self.dataset.collate_fn if hasattr(self.dataset, 'collate_fn') else None,
        )
        sampler = self.get_sampler()
        sample_gt, sample, cond_vis = [], [], []
        for i in range(0, num_samples, batch_size):
            batch = min(batch_size, num_samples - i)
            data = next(iter(dataloader))
            n_ent = sum(len(l) for l in data['part_layouts'][:batch])          # part_masks are per layout entry
            data = {k: (v[:n_ent].cuda() if k == 'part_masks' else v[:batch].cuda() if not isinstance(v, list) else v[:batch])
                    for k, v in data.items() if k not in drop}
            noise = data['x_0'].replace(torch.randn_like(data['x_0'].feats))
            sample_gt.append(data['x_0'])
            cond_vis.append(self.vis_cond(**data))
            del data['x_0']
            args = self.get_inference_cond(**data)
            res = sampler.sample(self.models['denoiser'], noise=noise, **args,
                                 steps=50, cfg_strength=3.0, verbose=verbose)
            sample.append(res.samples)
        sample_gt = sp.sparse_cat(sample_gt)
        sample = sp.sparse_cat(sample)
        sample_dict = {
            'sample_gt': {'value': sample_gt, 'type': 'sample'},
            'sample': {'value': sample, 'type': 'sample'},
        }
        sample_dict.update(dict_reduce(cond_vis, None, {
            'value': lambda x: torch.cat(x, dim=0),
            'type': lambda x: x[0],
        }))
        return sample_dict


class PartSLatTrainer(ArticulationLossMixin, ImageConditionedSparseFlowMatchingCFGTrainer):
    """
    Phase-1 SLat trainer: PartSLatFlowModel (LoRA) + ArticulationHead on datasets.PartSLatDataset. See
    ArticulationLossMixin. One batch entry is one object (rows grouped by layout entry, the whole-object entry first). A
    single denoiser forward returns the velocity and the bottleneck tokens; the head reads the tokens of the real parts
    (whole-object entries removed). Loss = flow-matching MSE over every row (whole-object entry included) + the
    articulation loss on the sampled timestep's tokens.

    Args:
        i_eval_articulation (int): articulation evaluation interval, 0 = off.
        other args: as ImageConditionedSparseFlowMatchingCFGTrainer.
    """
    pass
