"""Object-indexed structured-latent dataset of rest-state generation (phase 1): all parts of one object form one training
instance and are denoised jointly."""
import os
import json
from typing import *

import numpy as np
import pandas as pd
import torch

from ..modules.sparse.basic import SparseTensor
from ..utils.data_utils import load_balanced_group_indices
from ..utils import articulation as _art
from .components import load_view
from .hidden_parts import hidden_parts_all_roots
from .structured_latent import SLat
from ..utils.part_layout import part_order_key, stitch_whole_object


PART_TARGET_KEYS = ('joint', 'label', 'origin', 'dir', 'art_range', 'movable')


class PartSLatDataset(SLat):
    """
    Phase-1 structured-latent dataset: rest-state photo, parts hidden at rest dropped (hidden_parts.py).

    One instance = one object (an `is_assembly` metadata row):
        x_0 (via collate) : SparseTensor, batch id = object, rows ordered
                            [whole-object entry][part 1][part 2]...[part K] (parts in `part_order_key` order)
        part_layouts      : List[slice] per object, object-local, one per entry
                            (position 0 = whole-object entry, 1..K = real parts)
        part_instances    : List[int], the metadata `instance` id of each real part in layout order
                            (position i+1 <-> part_instances[i])
        cond              : (3, S, S) full-object RGB view
        part_masks        : (K+1, S, S) binary masks in layout order: the photo foreground for the whole-object entry,
                            then the seg of each part
        joint/label/origin/dir/art_range/movable : articulation targets of the real parts, (K,) / (K, 3) / (K, 2),
                            layout order, as utils.articulation.encode builds them

    Args:
        roots (str): comma-separated dataset roots
        latent_model (str): SLat latent folder / metadata column suffix (`latents/<latent_model>`). A root that only
            has the name without the '_bl' suffix (latents encoded from its `renders/` folder) uses that one.
        normalization (dict): per-channel mean / std of the SLat features
        max_num_voxels (int): per-object token budget, counted as 2 x sum(part voxels) (an upper bound: the
            whole-object entry before deduplication)
        split (str): keep objects whose 'split' column matches; '' disables
        image_size (int): side of the conditioning image
        cond_subdir (str): rest-state render folder
        pretrained_slat_dec (str): SLat decoder for visualize_sample
    """
    MIN_PARTS = 2                   # objects with fewer real parts are dropped
    HIDDEN_MIN_PX = 300             # hidden-at-rest threshold, hidden_parts.load_hidden_parts
    LABEL_VOCAB = 'v2'              # frozen label vocabulary of utils.articulation (never derived from the csv)
    CAT_KEYS: Tuple[str, ...] = PART_TARGET_KEYS     # per-part / per-row item keys, concatenated over objects by collate_fn

    def __init__(self, roots: str, *, latent_model: str, normalization: Optional[dict] = None,
                 max_num_voxels: int = 98304, split: str = 'train', image_size: int = 518,
                 cond_subdir: str = 'renders_cond',
                 pretrained_slat_dec: str = 'microsoft/TRELLIS-image-large/ckpts/slat_dec_gs_swin8_B_64l8gs32_fp16'):
        # constructor arguments, for rebuilding the dataset (the trainer's evaluation loaders)
        self._ctor = ((roots,), dict(latent_model=latent_model, normalization=normalization,
                                     max_num_voxels=max_num_voxels, split=split, image_size=image_size,
                                     cond_subdir=cond_subdir, pretrained_slat_dec=pretrained_slat_dec))
        self.split = split
        self.image_size = int(image_size)
        self.cond_subdir = cond_subdir
        self._parts: Dict[str, pd.DataFrame] = {}      # assembly_key -> its part rows
        self._hidden_map = hidden_parts_all_roots(roots.split(','), self.HIDDEN_MIN_PX)
        super().__init__(roots, latent_model=latent_model, normalization=normalization,
                         max_num_voxels=max_num_voxels, pretrained_slat_dec=pretrained_slat_dec)
        # SLat sets loads from the row's num_voxels (the assembly shell here) -> use the token bound
        self.loads = [int(self.metadata.loc[sha, 'pg_tokens']) for _, sha in self.instances]
        self.label_vocab = _art.resolve_label_vocab(self.LABEL_VOCAB, pd.read_csv(os.path.join(self.roots[0], 'metadata.csv')))

    # ------------------------------------------------------------------ metadata
    def _is_hidden(self, parts):
        """Boolean Series over part rows: the part is hidden at rest."""
        hidden = self._hidden_map
        return parts.apply(lambda r: int(r['instance']) in hidden.get(r['assembly_key'], set()), axis=1)

    def _latent_name(self, columns=None, root: Optional[str] = None) -> str:
        """latent_model, or the same without '_bl' when only that exists (metadata column / folder)."""
        name = self.latent_model
        if columns is not None:
            if f'latent_{name}' in columns:
                return name
            if name.endswith('_bl') and f'latent_{name[:-3]}' in columns:
                return name[:-3]
            raise KeyError(f'no latent column for {name} in metadata')
        if root is not None and not os.path.isdir(os.path.join(root, 'latents', name)) and name.endswith('_bl') \
                and os.path.isdir(os.path.join(root, 'latents', name[:-3])):
            return name[:-3]
        return name

    def filter_metadata(self, metadata):
        stats = {}
        lat = f'latent_{self._latent_name(columns=metadata.columns)}'
        parts = metadata[~metadata['is_assembly']]
        drop = self._is_hidden(parts)
        stats['Hidden parts dropped'] = int(drop.sum())
        parts = parts[~drop]                             # everything below (completeness, token budget) counts the kept parts only
        n_all = parts.groupby('assembly_key').size()
        ok = parts[parts[lat]].groupby('assembly_key').agg(n=('sha256', 'size'), tokens=('num_voxels', 'sum'))

        asm = metadata[metadata['is_assembly']]
        stats['Objects'] = len(asm)
        if self.split:
            asm = asm[asm['split'] == self.split]
            stats[f'Split {self.split}'] = len(asm)
        complete = ok.index[(ok['n'] == n_all.reindex(ok.index)) & (ok['n'] >= self.MIN_PARTS)]
        asm = asm[asm['assembly_key'].isin(complete)]
        stats[f'All parts have SLAT latents, >= {self.MIN_PARTS} parts'] = len(asm)
        asm = asm.assign(pg_tokens=(2 * ok.loc[asm['assembly_key'], 'tokens'].values).astype(int))
        asm = asm[asm['pg_tokens'] <= self.max_num_voxels]
        stats[f'2 x part tokens <= {self.max_num_voxels}'] = len(asm)

        kept = parts[parts['assembly_key'].isin(asm['assembly_key'])]
        for key, df in kept.groupby('assembly_key'):
            self._parts[key] = df[['sha256', 'instance', 'mask_value', 'num_voxels']].sort_values('instance')
        asm = asm[asm['cond_rendered']]
        stats['Cond rendered'] = len(asm)
        return asm, stats

    # ------------------------------------------------------------------ items
    def _articulation(self, root: str, key: str) -> dict:
        return json.load(open(os.path.join(root, 'raw', key.replace('__', os.sep), 'parts', 'articulation.json')))['instances']

    def _load_part(self, root: str, sha: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """(coords (n, 3) int32, normalized feats (n, C)) of one part latent."""
        d = np.load(os.path.join(root, 'latents', self._latent_name(root=root), f'{sha}.npz'))
        c = torch.tensor(d['coords']).int()
        f = torch.tensor(d['feats']).float()
        if self.normalization is not None:
            f = (f - self.mean) / self.std
        return c, f

    def _object_entries(self, root: str, rows: pd.DataFrame):
        """Load the parts of `rows`, sort them (part_order_key) and prepend the whole-object entry.

        Returns:
            pack (coords, feats, part_layouts, part_instances), the sorted per-part coords / feats lists, and
            {instance: mask_value}
        """
        coords_list, feats_list, inst, mv = [], [], [], {}
        for _, r in rows.iterrows():
            c, f = self._load_part(root, r['sha256'])
            coords_list.append(c); feats_list.append(f); inst.append(int(r['instance'])); mv[int(r['instance'])] = int(r['mask_value'])
        order = sorted(range(len(inst)), key=lambda i: part_order_key(coords_list[i]))
        coords_list = [coords_list[i] for i in order]
        feats_list = [feats_list[i] for i in order]
        inst = [inst[i] for i in order]

        wc, wf = stitch_whole_object(coords_list, feats_list)          # union of exactly the item's slots
        entries_c = [wc] + coords_list
        entries_f = [wf] + feats_list
        layouts, start = [], 0
        for c in entries_c:
            layouts.append(slice(start, start + len(c))); start += len(c)
        pack = {
            'coords': torch.cat(entries_c),
            'feats': torch.cat(entries_f),
            'part_layouts': layouts,
            'part_instances': inst,
        }
        return pack, coords_list, feats_list, mv

    def _targets(self, art: dict, inst: List[int]) -> dict:
        """Articulation targets of the parts `inst` (layout order) from an articulation.json 'instances' dict."""
        enc = [_art.encode(art[str(i)], self.label_vocab) for i in inst]
        return {
            'joint': torch.tensor(np.array([e['joint'] for e in enc]), dtype=torch.long),
            'label': torch.tensor(np.array([e['label'] for e in enc]), dtype=torch.long),
            'origin': torch.tensor(np.array([e['origin'] for e in enc]), dtype=torch.float32),
            'dir': torch.tensor(np.array([e['dir'] for e in enc]), dtype=torch.float32),
            'art_range': torch.tensor(np.array([e['range'] for e in enc]), dtype=torch.float32),
            'movable': torch.tensor(np.array([e['movable'] for e in enc]), dtype=torch.float32),
        }

    @staticmethod
    def _part_masks(seg: np.ndarray, mv: Dict[int, int], inst: List[int]) -> torch.Tensor:
        """(K+1, S, S) binary masks in layout order: photo foreground for the whole-object entry, then each part."""
        masks = [seg > 0] + [seg == mv[i] for i in inst]
        return torch.tensor(np.stack(masks)).float()

    def get_instance(self, root, instance):
        pack, _, _, mv = self._object_entries(root, self._parts[instance])
        pack.update(self._targets(self._articulation(root, instance), pack['part_instances']))
        cond, seg, _ = load_view(os.path.join(root, self.cond_subdir, instance), None, self.image_size)
        pack['cond'] = cond
        pack['part_masks'] = self._part_masks(seg, mv, pack['part_instances'])
        return pack

    @classmethod
    def collate_fn(cls, batch, split_size=None):
        if split_size is None:
            groups = [list(range(len(batch)))]
        else:
            groups = [g for g in load_balanced_group_indices([b['coords'].shape[0] for b in batch], split_size) if g]
        packs = []
        for group in groups:
            sub = [batch[i] for i in group]
            coords, feats, layout, start = [], [], [], 0
            for i, b in enumerate(sub):
                n = b['coords'].shape[0]
                coords.append(torch.cat([torch.full((n, 1), i, dtype=torch.int32), b['coords']], dim=-1))
                feats.append(b['feats'])
                layout.append(slice(start, start + n)); start += n
            x = SparseTensor(coords=torch.cat(coords), feats=torch.cat(feats))
            x._shape = torch.Size([len(sub), *sub[0]['feats'].shape[1:]])
            x.register_spatial_cache('layout', layout)
            pack = {
                'x_0': x,
                'part_layouts': [b['part_layouts'] for b in sub],     # nested: not flattened
                'part_instances': [b['part_instances'] for b in sub],
            }
            for k in cls.CAT_KEYS:                                      # per part / per row -> concat over objects
                pack[k] = torch.cat([b[k] for b in sub], dim=0)
            pack['part_masks'] = torch.cat([b['part_masks'] for b in sub], dim=0)   # per layout entry -> concat
            for k, v in sub[0].items():                                 # per-object extras (cond, ...)
                if k in pack or k in ('coords', 'feats'):
                    continue
                pack[k] = torch.stack([b[k] for b in sub]) if isinstance(v, torch.Tensor) else [b[k] for b in sub]
            packs.append(pack)
        return packs[0] if split_size is None else packs
