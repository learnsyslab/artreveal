"""Sparse-structure (SS) flow denoiser: the TRELLIS SS denoiser run on all parts of an object at once."""
from typing import *
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..modules.spatial import patchify, unpatchify
from .sparse_structure_flow import SparseStructureFlowModel
from .sparse_elastic_mixin import SparseTransformerElasticMixin


class DenseTransformerElasticMixin(SparseTransformerElasticMixin):
    """
    Elastic memory management (adaptive gradient checkpointing of the first blocks) for the dense part denoisers.
    The checkpointing policy is the one of the sparse transformers; the input size is parts x tokens per part.
    """
    def _get_input_size(self, x: torch.Tensor, *args, **kwargs):
        return x.shape[0] * (self.resolution // self.patch_size) ** 3


class PartSSFlowModel(SparseStructureFlowModel):
    """
    Phase-1 SS denoiser: all parts of an object denoised jointly.

    Conditioning: the DINOv2 tokens of the object photo, with a binary part mask added to the patch tokens through a
    learned 2-row embedding, (1 - m) * mask_emb[0] + m * mask_emb[1] with m the mask coverage of each patch. The cls
    and register tokens are left untouched. mask_emb is zero-initialized, so the model starts as the pretrained
    single-object denoiser.

    Layout: x is (P, C, R, R, R) with P = B * num_parts, parts grouped object-major, the same part count for every
    object in the call. t and cond are given per object (B,) / (B, L, C) or per part (P,) / (P, L, C).
    """
    cond_prefix_tokens = 5          # cls + 4 register tokens of DINOv2 ViT-L/14-reg

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mask_emb = nn.Embedding(2, self.cond_channels)
        nn.init.zeros_(self.mask_emb.weight)

    def _tag_cond(self, cond: torch.Tensor, part_mask: torch.Tensor) -> torch.Tensor:
        """(P, L, C) cond + (P, H, W) part masks -> cond with the mask embedding added to the patch tokens."""
        n_patch = cond.shape[1] - self.cond_prefix_tokens
        grid = int(round(n_patch ** 0.5))
        assert grid * grid == n_patch, \
            f"cond has {n_patch} patch tokens after {self.cond_prefix_tokens} prefix tokens, not a square grid"
        if part_mask.dim() == 3:
            part_mask = part_mask.unsqueeze(1)
        m = F.adaptive_avg_pool2d(part_mask.float(), grid).reshape(part_mask.shape[0], -1, 1)
        emb = (1 - m) * self.mask_emb.weight[0] + m * self.mask_emb.weight[1]
        return torch.cat([cond[:, :self.cond_prefix_tokens],
                          cond[:, self.cond_prefix_tokens:] + emb.to(cond.dtype)], dim=1)

    @staticmethod
    def _block_forward(block, h: torch.Tensor, mod: torch.Tensor, context: torch.Tensor, K: int) -> torch.Tensor:
        """ModulatedTransformerCrossBlock with the self-attention run per object (K parts x L tokens) and the
        cross-attention per part (each part sees its own mask-tagged cond)."""
        def _fwd(x, mod, context):
            if block.share_mod:
                shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod.chunk(6, dim=1)
            else:
                shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = block.adaLN_modulation(mod).chunk(6, dim=1)
            P, L, C = x.shape
            g = block.norm1(x)
            g = g * (1 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)
            g = block.self_attn(g.reshape(P // K, K * L, C)).reshape(P, L, C)
            x = x + g * gate_msa.unsqueeze(1)
            g = block.norm2(x)
            x = x + block.cross_attn(g, context)
            g = block.norm3(x)
            g = g * (1 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)
            x = x + block.mlp(g) * gate_mlp.unsqueeze(1)
            return x
        if block.use_checkpoint:
            return torch.utils.checkpoint.checkpoint(_fwd, h, mod, context, use_reentrant=False)
        return _fwd(h, mod, context)

    def _check_no_assembly(self, z_assembly):
        if z_assembly is not None:
            raise ValueError(f'{type(self).__name__} takes no assembly conditioning')

    def _check_parts(self, x: torch.Tensor, num_parts: Optional[int]) -> int:
        """Validate the part layout of x and return the number of parts per object."""
        if num_parts is None:
            raise ValueError("num_parts (parts per object, identical for every object in the call) is required")
        K = int(num_parts)
        assert x.shape[0] % K == 0, f"{x.shape[0]} part latents are not a multiple of num_parts={K}"
        assert [*x.shape[1:]] == [self.in_channels, *[self.resolution] * 3], f"Input shape mismatch, got {x.shape}"
        return K

    def _per_part(self, t: torch.Tensor, cond: torch.Tensor, part_mask: Optional[torch.Tensor], K: int, P: int):
        """Broadcast per-object t / cond to the parts and tag cond with the part masks."""
        B = P // K
        if t.shape[0] != P:
            assert t.shape[0] == B, f"t has {t.shape[0]} entries, expected {B} (objects) or {P} (parts)"
            t = t.repeat_interleave(K, dim=0)
        if cond.shape[0] != P:
            assert cond.shape[0] == B, f"cond has {cond.shape[0]} entries, expected {B} (objects) or {P} (parts)"
            cond = cond.repeat_interleave(K, dim=0)
        if part_mask is not None:
            assert part_mask.shape[0] == P, f"part_mask has {part_mask.shape[0]} entries, expected {P}"
            cond = self._tag_cond(cond, part_mask)
        return t, cond

    def _run_blocks(self, h: torch.Tensor, t_emb: torch.Tensor, cond: torch.Tensor, K: int, **kwargs) -> torch.Tensor:
        for block in self.blocks:
            h = self._block_forward(block, h, t_emb, cond, K)
        return h

    def _denoise(self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor, K: int, **kwargs) -> torch.Tensor:
        """The SparseStructureFlowModel forward with the transformer blocks replaced by `_run_blocks`."""
        h = patchify(x, self.patch_size)
        h = h.view(*h.shape[:2], -1).permute(0, 2, 1).contiguous()
        h = self.input_layer(h)
        h = h + self.pos_emb[None]
        t_emb = self.t_embedder(t)
        if self.share_mod:
            t_emb = self.adaLN_modulation(t_emb)
        t_emb = t_emb.type(self.dtype)
        h = h.type(self.dtype)
        cond = cond.type(self.dtype)
        h = self._run_blocks(h, t_emb, cond, K, **kwargs)
        h = h.type(x.dtype)
        h = F.layer_norm(h, h.shape[-1:])
        h = self.out_layer(h)
        h = h.permute(0, 2, 1).view(h.shape[0], h.shape[2], *[self.resolution // self.patch_size] * 3)
        h = unpatchify(h, self.patch_size).contiguous()
        return h

    def forward(self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor,
                part_mask: Optional[torch.Tensor] = None, num_parts: Optional[int] = None,
                z_assembly: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: (P, C, R, R, R) noisy part latents, P = B * num_parts, object-major.
            t: (B,) or (P,) timesteps.
            cond: (B, L, C_cond) or (P, L, C_cond) DINOv2 tokens of the photo.
            part_mask: (P, H, W) mask of every part in the photo. None -> no mask tagging.
            num_parts: parts per object.
            z_assembly: accepted so callers that pass an assembly latent slot through stay valid; must be None.
        """
        self._check_no_assembly(z_assembly)
        K = self._check_parts(x, num_parts)
        t, cond = self._per_part(t, cond, part_mask, K, x.shape[0])
        return self._denoise(x, t, cond, K)


class ElasticPartSSFlowModel(DenseTransformerElasticMixin, PartSSFlowModel):
    """PartSSFlowModel with elastic memory management (training: `use_checkpoint: false` on the model and an `elastic`
    block in the training config)."""
    pass
