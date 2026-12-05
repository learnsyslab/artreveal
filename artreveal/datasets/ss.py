"""Object-indexed per-part sparse-structure dataset of rest-state generation (phase 1): all parts of one object are one
training instance."""
import os
from typing import *

import numpy as np
import pandas as pd
import torch

from .components import load_view
from .hidden_parts import hidden_parts_all_roots
from .sparse_structure_latent import SparseStructureLatent


class PartSSDataset(SparseStructureLatent):
    """
    Phase-1 per-part SS dataset, for models.PartSSFlowModel. Denoising targets stay per part; the image, the timestep
    (sampled per object by the trainer) and the self-attention scope are per object. No whole-object entry and no part
    sorting: identity comes from the masks, and the model is permutation-equivariant over parts. Parts hidden at rest
    (hidden_parts.py) are dropped, so the object holds exactly the slots a rest photo can produce.

    One instance = one object (an `is_assembly` metadata row):
        x_0            : (K, 8, 16, 16, 16) part SS latents, instance order
        cond           : (3, S, S) full-object RGB view of the rest state
        part_mask      : (K, S, S) binary mask per part, same crop
        part_instances : List[int] metadata `instance` id per part (K)

    Args:
        roots (str): comma-separated dataset roots
        latent_model (str): SS latent folder / metadata column suffix (`ss_latents/<latent_model>`)
        split (str): keep objects whose 'split' column matches; '' disables
        image_size (int): side of the conditioning image
        cond_subdir (str): rest-state render folder
        pretrained_ss_dec (str): SS decoder for visualize_sample
    """
    MIN_PARTS = 2                   # objects with fewer parts are dropped
    MAX_PARTS_PER_BATCH = 24        # cap on parts per object and per micro-batch
    HIDDEN_MIN_PX = 300             # hidden-at-rest threshold, hidden_parts.load_hidden_parts
    OBJECT_KEYS: Tuple[str, ...] = ()       # extra per-object item keys, stacked by collate_fn
    SLOT_KEYS: Tuple[str, ...] = ()         # extra per-slot item keys, concatenated by collate_fn

    def __init__(self, roots: str, *, latent_model: str, split: str = 'train', image_size: int = 518,
                 cond_subdir: str = 'renders_cond',
                 pretrained_ss_dec: str = 'microsoft/TRELLIS-image-large/ckpts/ss_dec_conv3d_16l8_fp16'):
        self.split = split
        self.image_size = int(image_size)
        self.cond_subdir = cond_subdir
        self._parts: Dict[str, pd.DataFrame] = {}         # assembly_key -> its part rows
        self._hidden_map = hidden_parts_all_roots(roots.split(','), self.HIDDEN_MIN_PX)
        super().__init__(roots, latent_model=latent_model, pretrained_ss_dec=pretrained_ss_dec)

    def _is_hidden(self, parts):
        """Boolean Series over part rows: the part is hidden at rest."""
        hidden = self._hidden_map
        return parts.apply(lambda r: int(r['instance']) in hidden.get(r['assembly_key'], set()), axis=1)

    def filter_metadata(self, metadata):
        stats = {}
        lat = f'ss_latent_{self.latent_model}'
        parts = metadata[~metadata['is_assembly']]
        n_all = parts.groupby('assembly_key').size()
        n_ok = parts[parts[lat]].groupby('assembly_key').size()
        asm = metadata[metadata['is_assembly']]
        stats['Objects'] = len(asm)
        if self.split:
            asm = asm[asm['split'] == self.split]
            stats[f'Split {self.split}'] = len(asm)
        complete = n_ok.index[(n_ok == n_all.reindex(n_ok.index)) & (n_ok >= self.MIN_PARTS)]
        asm = asm[asm['assembly_key'].isin(complete)]
        stats[f'All parts have SS latents, >= {self.MIN_PARTS} parts'] = len(asm)
        asm = asm[asm['assembly_key'].map(n_ok) <= self.MAX_PARTS_PER_BATCH]
        stats[f'<= {self.MAX_PARTS_PER_BATCH} parts'] = len(asm)
        kept = parts[parts['assembly_key'].isin(asm['assembly_key'])]
        drop = self._is_hidden(kept)
        kept = kept[~drop]
        n_left = kept.groupby('assembly_key').size()
        asm = asm[asm['assembly_key'].map(n_left).fillna(0) >= self.MIN_PARTS]
        stats[f'Hidden parts dropped ({int(drop.sum())} parts), objects with >= {self.MIN_PARTS} parts left'] = len(asm)
        kept = kept[kept['assembly_key'].isin(asm['assembly_key'])]
        for key, df in kept.groupby('assembly_key'):
            self._parts[key] = df[['sha256', 'instance', 'mask_value']].sort_values('instance')
        asm = asm[asm['cond_rendered']]
        stats['Cond rendered'] = len(asm)
        return asm, stats

    def _latent(self, root: str, sha: str) -> torch.Tensor:
        return torch.tensor(np.load(os.path.join(root, 'ss_latents', self.latent_model, f'{sha}.npz'))['mean']).float()

    def get_instance(self, root, instance):
        rows = self._parts[instance]
        zs = [self._latent(root, r['sha256']) for _, r in rows.iterrows()]
        cond, seg, _ = load_view(os.path.join(root, self.cond_subdir, instance), None, self.image_size)
        return {
            'x_0': torch.stack(zs),
            'part_instances': [int(i) for i in rows['instance']],
            'cond': cond,
            'part_mask': torch.stack([torch.tensor(seg == int(v)) for v in rows['mask_value']]).float(),
        }

    @classmethod
    def collate_fn(cls, batch, split_size=None):
        """Groups the objects by part count K and emits one micro-batch per group (at most MAX_PARTS_PER_BATCH parts), so
        the model's object-level regroup is a plain reshape:
            x_0 (B*K, 8, 16, 16, 16) object-major | cond (B, 3, S, S) | part_mask (B*K, S, S)
            num_parts = K | part_instances = List[List[int]]
        """
        by_k: Dict[int, list] = {}
        for b in batch:
            by_k.setdefault(b['x_0'].shape[0], []).append(b)
        packs = []
        for K, objs in sorted(by_k.items()):
            per_mb = max(1, cls.MAX_PARTS_PER_BATCH // K)
            for s in range(0, len(objs), per_mb):
                sub = objs[s:s + per_mb]
                pack = {
                    'x_0': torch.cat([b['x_0'] for b in sub]),                 # (B*K, 8, 16^3)
                    'cond': torch.stack([b['cond'] for b in sub]),             # (B, 3, S, S)
                    'part_mask': torch.cat([b['part_mask'] for b in sub]),     # (B*K, S, S)
                    'num_parts': K,
                    'part_instances': [b['part_instances'] for b in sub],
                }
                for k in cls.OBJECT_KEYS:                                      # per object -> (B, ...)
                    pack[k] = torch.stack([b[k] for b in sub])
                for k in cls.SLOT_KEYS:                                        # per slot -> (B*K, ...)
                    pack[k] = torch.cat([b[k] for b in sub])
                packs.append(pack)
        if split_size is None:
            # single-pack callers (dataset snapshot): return the largest group only
            return max(packs, key=lambda p: p['x_0'].shape[0])
        return packs
