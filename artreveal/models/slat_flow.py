"""Structured-latent (SLat) flow denoiser: all parts of an object plus a whole-object entry denoised jointly."""
from typing import *
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..modules import sparse as sp
from .sparse_elastic_mixin import SparseTransformerElasticMixin
from .structured_latent_flow import SLatFlowModel


class PartSLatFlowModel(SLatFlowModel):
    """
    Phase-1 SLat denoiser over all parts of an object, plus a whole-object entry, in one SLat sequence. The sparse
    convolutions of the input / output blocks run per part, so two parts sharing a voxel never mix; the transformer runs
    per object, so every part attends to every other part.

    Batch-id regimes of the sparse tensors:
        input  : coords[:, 0] = object id                    (dataset contract)
        convs  : coords[:, 0] = part id (global, 0..P-1)     input / output blocks
        attn   : coords[:, 0] = object id                    transformer blocks
        output : coords[:, 0] = object id                    (restored, same row order)
    The object -> part switch builds a new SparseTensor; the part -> object -> part round trip goes through
    `.replace()` so the downsample caches the upsample needs survive.

    Part identity in the transformer: an additive embedding `part_pe_proj(part_pe[i])` on the tokens of the entry at
    layout position i (position 0 = the whole-object entry), with `part_pe_proj` zero-initialized; and the per-part
    cross-attention, where entry i sees the photo tokens tagged with its own binary mask through the zero-initialized
    2-row `mask_emb` (the whole-object entry takes the full foreground mask).
    """
    cond_prefix_tokens = 5          # cls + 4 register tokens of DINOv2 ViT-L/14-reg
    part_max_size = 50              # entries per object, including the whole-object entry, are at most part_max_size + 1
    part_id_offset = 0              # part_pe row = layout position (row 0 = the whole-object entry)
    use_part_mask = True            # cross-attention is always per entry with its mask-tagged cond
    region_channels = 0             # no region channel on the SLat input

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.part_pe = nn.Embedding(self.part_max_size + 1, self.model_channels)
        self.part_pe_proj = nn.Linear(self.model_channels, self.model_channels)
        nn.init.normal_(self.part_pe.weight, std=0.02)
        nn.init.zeros_(self.part_pe_proj.weight)
        nn.init.zeros_(self.part_pe_proj.bias)
        self.mask_emb = nn.Embedding(2, self.cond_channels)
        nn.init.zeros_(self.mask_emb.weight)

    def _tag_cond_parts(self, cond: torch.Tensor, part_masks: torch.Tensor, part_to_obj: torch.Tensor) -> torch.Tensor:
        """(B, L, C) object cond -> (P, L, C) per-entry cond: each entry gets its object's tokens plus its own binary mask
        through the 2-row mask_emb (patch tokens only; the cls / register prefix is left untouched)."""
        n_patch = cond.shape[1] - self.cond_prefix_tokens
        grid = int(round(n_patch ** 0.5))
        assert grid * grid == n_patch, f"cond has {n_patch} patch tokens after {self.cond_prefix_tokens} prefix tokens, not a square grid"
        assert part_masks.shape[0] == part_to_obj.shape[0], f"{part_masks.shape[0]} part masks for {part_to_obj.shape[0]} layout entries"
        if part_masks.dim() == 3:
            part_masks = part_masks.unsqueeze(1)
        m = F.adaptive_avg_pool2d(part_masks.float(), grid).reshape(part_masks.shape[0], -1, 1)
        emb = (1 - m) * self.mask_emb.weight[0] + m * self.mask_emb.weight[1]
        cp = cond[part_to_obj]
        return torch.cat([cp[:, :self.cond_prefix_tokens], cp[:, self.cond_prefix_tokens:] + emb.to(cp.dtype)], dim=1)

    @staticmethod
    def _masked_block(block, x: sp.SparseTensor, mod: torch.Tensor, cond_part: torch.Tensor, part_bid: torch.Tensor) -> sp.SparseTensor:
        """One ModulatedSparseTransformerCrossBlock with self-attention + MLP in the object regime (x's batch ids) and
        cross-attention in the part regime (part_bid), each entry attending to its own tagged cond."""
        if block.share_mod:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod.chunk(6, dim=1)
        else:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = block.adaLN_modulation(mod).chunk(6, dim=1)
        h = x.replace(block.norm1(x.feats))
        h = h * (1 + scale_msa) + shift_msa
        h = block.self_attn(h)
        h = h * gate_msa
        x = x + h
        xp = sp.SparseTensor(feats=block.norm2(x.feats), coords=torch.cat([part_bid.view(-1, 1).to(x.coords.dtype), x.coords[:, 1:]], dim=1))
        hp = block.cross_attn(xp, cond_part)
        x = x.replace(x.feats + hp.feats)
        h = x.replace(block.norm3(x.feats))
        h = h * (1 + scale_mlp) + shift_mlp
        h = block.mlp(h)
        h = h * gate_mlp
        x = x + h
        return x

    def _layout_ids(self, x: sp.SparseTensor, part_layouts: List[List[slice]]):
        """
        Validate part_layouts against x and return, on x's device:
            part_bid    (N,)  global entry id of every input row
            part_to_obj (P,)  object id of every entry
            pe_ids      (P,)  part_pe row of every entry (its layout position)
        """
        B = len(part_layouts)
        assert x.shape[0] == B, f"x has {x.shape[0]} objects but part_layouts has {B}"
        counts, part_to_obj, part_pos = [], [], []
        for b, lay in enumerate(part_layouts):
            n_rows = x.layout[b].stop - x.layout[b].start
            assert len(lay) >= 1, f"object {b} has an empty part layout"
            expect = 0
            for i, sl in enumerate(lay):
                assert sl.start == expect and sl.stop > sl.start, \
                    f"object {b}: part slices must be contiguous, non-empty and start at 0 (got {lay})"
                expect = sl.stop
                counts.append(sl.stop - sl.start)
                part_to_obj.append(b)
                part_pos.append(i)
            assert expect == n_rows, \
                f"object {b}: layout covers {expect} rows but the object has {n_rows}"
        dev = x.coords.device
        counts = torch.tensor(counts, device=dev)
        part_to_obj = torch.tensor(part_to_obj, device=dev)
        pe_ids = torch.tensor(part_pos, device=dev)
        assert int(pe_ids.max()) <= self.part_max_size, \
            f"part index {int(pe_ids.max())} exceeds part_max_size={self.part_max_size}"
        part_bid = torch.repeat_interleave(torch.arange(len(counts), device=dev), counts)
        assert torch.equal(x.coords[:, 0].long(), part_to_obj[part_bid]), \
            "rows of x are not grouped by object in batch-id order"
        return part_bid, part_to_obj, pe_ids

    def _input_tokens(self, x: sp.SparseTensor, **kwargs) -> sp.SparseTensor:
        return self.input_layer(x)

    def _run_blocks(self, h: sp.SparseTensor, t_emb: torch.Tensor, cond_part: torch.Tensor, part_bid_ds: torch.Tensor,
                    part_to_obj: torch.Tensor, **kwargs) -> sp.SparseTensor:
        for block in self.blocks:
            if getattr(block, 'use_checkpoint', False):
                h = torch.utils.checkpoint.checkpoint(self._masked_block, block, h, t_emb, cond_part, part_bid_ds, use_reentrant=False)
            else:
                h = self._masked_block(block, h, t_emb, cond_part, part_bid_ds)
        return h

    def _denoise(self, x: sp.SparseTensor, t: torch.Tensor, cond: torch.Tensor, part_layouts: List[List[slice]],
                 return_features: bool, part_masks: torch.Tensor, **kwargs):
        part_bid, part_to_obj, pe_ids = self._layout_ids(x, part_layouts)
        orig_bid = x.coords[:, :1]
        cdt = x.coords.dtype

        t_emb = self.t_embedder(t)
        if self.share_mod:
            t_emb = self.adaLN_modulation(t_emb)
        t_emb = t_emb.type(self.dtype)              # (B, C)   object regime
        t_emb_part = t_emb[part_to_obj]              # (P, C)   part regime
        cond = cond.type(self.dtype)

        # regime 1: parts (convolutions must not mix parts sharing a coordinate)
        h = self._input_tokens(x, **kwargs).type(self.dtype)
        h = sp.SparseTensor(feats=h.feats,
                            coords=torch.cat([part_bid.view(-1, 1).to(cdt), h.coords[:, 1:]], dim=1))
        skips = []
        for block in self.input_blocks:
            h = block(h, t_emb_part)
            skips.append(h.feats)
        h_part = h                                   # keeps the downsample caches

        # regime 2: objects (attention across all parts)
        part_bid_ds = h.coords[:, 0].long()          # row count changed by downsampling
        h = sp.SparseTensor(feats=h.feats,
                            coords=torch.cat([part_to_obj[part_bid_ds].view(-1, 1).to(cdt),
                                              h.coords[:, 1:]], dim=1))
        if self.pe_mode == "ape":
            h = h + self.pos_embedder(h.coords[:, 1:]).type(self.dtype)
        h = h + self.part_pe_proj(self.part_pe(pe_ids[part_bid_ds])).type(self.dtype)
        cond_part = self._tag_cond_parts(cond, part_masks.to(cond.device), part_to_obj).type(self.dtype)   # (P, L, C)
        h = self._run_blocks(h, t_emb, cond_part, part_bid_ds, part_to_obj, **kwargs)

        # regime 3: parts again (upsampling needs the part-regime caches)
        h = h_part.replace(h.feats)
        body = h if return_features else None        # bottleneck tokens, one batch entry per layout entry
        for block, skip in zip(self.out_blocks, reversed(skips)):
            if self.use_skip_connection:
                h = block(h.replace(torch.cat([h.feats, skip], dim=1)), t_emb_part)
            else:
                h = block(h, t_emb_part)

        h = h.replace(F.layer_norm(h.feats, h.feats.shape[-1:]))
        h = self.out_layer(h.type(x.dtype))
        # upsampling restores the input row order, so the input batch column is valid again
        h = sp.SparseTensor(feats=h.feats, coords=torch.cat([orig_bid, h.coords[:, 1:]], dim=1))
        return (h, body) if return_features else h

    @staticmethod
    def _check_inputs(part_layouts, part_masks, region=None):
        if region is not None:
            raise ValueError("the SLat denoisers take no region channel")
        if part_layouts is None:
            raise ValueError("part_layouts (List[List[slice]], one slice per layout entry per object) is required")
        if part_masks is None:
            raise ValueError("part_masks (P, H, W) in layout order (whole-object entry first) is required")

    def forward(self, x: sp.SparseTensor, t: torch.Tensor, cond: torch.Tensor,
                part_layouts: Optional[List[List[slice]]] = None,
                return_features: bool = False,
                part_masks: Optional[torch.Tensor] = None,
                region: Optional[torch.Tensor] = None):
        """
        Args:
            x: noisy SLat, batch id = object; rows grouped by object (sorted batch id) and, inside an object, by entry
                in layout order.
            t: (B,) timesteps.
            cond: (B, L, C_cond) DINOv2 tokens of the photo.
            part_layouts: one list per object, one slice per entry (whole object first, then the parts), indexing that
                object's rows (object-local, starting at 0, contiguous, covering every row).
            return_features: also return the bottleneck tokens (post-transformer, model_channels) as a SparseTensor
                with one batch entry per layout entry, what the articulation head pools over.
            part_masks: (P, H, W) mask of every layout entry in the photo.
            region: accepted for the calling convention of the region-free models; must be None.
        """
        self._check_inputs(part_layouts, part_masks, region)
        return self._denoise(x, t, cond, part_layouts, return_features, part_masks)


class ElasticPartSLatFlowModel(SparseTransformerElasticMixin, PartSLatFlowModel):
    """PartSLatFlowModel with elastic memory management; the input size is the token count over all entries."""
    pass


def split_parts(x: sp.SparseTensor, part_layouts: List[List[slice]], drop_first: bool = True) -> sp.SparseTensor:
    """
    Object-regime SparseTensor (batch id = object, rows grouped by entry per part_layouts) -> part-regime SparseTensor
    with one batch entry per layout entry, in object-major / layout order. drop_first=True skips layout position 0 of
    every object (the whole-object entry), so the result has one entry per real part, the tensor the articulation head
    and its AABB snapping expect.
    """
    coords, feats, bid = [], [], 0
    for b, lay in enumerate(part_layouts):
        base = x.layout[b].start
        for i, sl in enumerate(lay):
            if drop_first and i == 0:
                continue
            rows = slice(base + sl.start, base + sl.stop)
            c = x.coords[rows].clone()
            c[:, 0] = bid
            coords.append(c); feats.append(x.feats[rows]); bid += 1
    return sp.SparseTensor(feats=torch.cat(feats), coords=torch.cat(coords))


def drop_first_entries(body: sp.SparseTensor, part_layouts: List[List[slice]]) -> sp.SparseTensor:
    """
    Part-regime SparseTensor (batch id = global entry index in object-major / layout order, as returned by
    PartSLatFlowModel(return_features=True)) -> the same with every object's whole-object entry (layout position 0)
    removed and the remaining entries renumbered 0..K-1. Row order is preserved.
    """
    n_per_obj = [len(lay) for lay in part_layouts]
    is_first = torch.zeros(sum(n_per_obj), dtype=torch.bool, device=body.coords.device)
    is_first[torch.tensor([0] + list(np.cumsum(n_per_obj)[:-1]), device=body.coords.device)] = True
    new_id = torch.cumsum(~is_first, 0) - 1            # valid for non-first entries
    bid = body.coords[:, 0].long()
    keep = ~is_first[bid]
    coords = body.coords[keep].clone()
    coords[:, 0] = new_id[bid[keep]].to(coords.dtype)
    return sp.SparseTensor(feats=body.feats[keep], coords=coords)
