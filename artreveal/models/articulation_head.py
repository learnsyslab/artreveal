"""Articulation head: per-part joint type, label, axis and range from the SLat denoiser's part tokens."""
from typing import *
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..modules import sparse as sp
from ..modules.sparse.attention import SparseMultiHeadAttention
from ..modules.transformer import AbsolutePositionEmbedder
from ..modules.norm import LayerNorm32
from ..modules.utils import convert_module_to_f16, convert_module_to_f32
from ..utils.articulation import RES, JOINT_TYPES, ROTATIONAL

_ROT_IDS = [i for i, t in enumerate(JOINT_TYPES) if t in ROTATIONAL]


class PartBlock(nn.Module):
    """Pre-norm part self-attention -> MLP."""
    def __init__(self, channels: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        # LayerNorm32 computes in fp32 even inside an fp16 module (as in the denoiser)
        self.norm1 = LayerNorm32(channels, eps=1e-6)
        self.self_attn = SparseMultiHeadAttention(channels, num_heads, type="self", attn_mode="full")
        self.norm3 = LayerNorm32(channels, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(channels, int(channels * mlp_ratio)),
            nn.GELU(approximate="tanh"),
            nn.Linear(int(channels * mlp_ratio), channels),
        )

    def forward(self, part: sp.SparseTensor) -> sp.SparseTensor:
        part = part + self.self_attn(part.replace(self.norm1(part.feats)))
        part = part.replace(part.feats + self.mlp(self.norm3(part.feats)))
        return part


class ArticulationHead(nn.Module):
    """
    Phase-1 head. Reads the bottleneck tokens of the SLat denoiser (model_channels features on the 32^3 transformer
    grid, one batch entry per part, already contextualized across parts by the denoiser's object-level attention),
    refines them with a few self-attention blocks and predicts, per part,
        joint  : joint-type logits                     (cross-entropy)
        label  : semantic-label logits                 (cross-entropy, ignore_index=-1)
        origin : axis origin, soft-argmax over the token positions
        dir    : unit axis direction                   (1 - cos)
        range  : scaled motion range (2,)
    See utils.articulation for the parameter codec and scaling.

    Args:
        latent_channels: input feature dimension (the SLat denoiser's model_channels).
        channels: width of the head.
        num_heads: attention heads.
        num_blocks: PartBlocks.
        n_labels: semantic labels (utils.articulation label vocabulary).
        mlp_ratio: MLP width ratio of the blocks.
        trunk_layers: Linear-SiLU-Dropout layers of the trunk on the pooled tokens.
        dropout: trunk dropout.
        use_fp16: run the projection and the blocks in float16 (as the denoiser); the output heads stay float32.
    """
    pos_res = 32                    # grid resolution of the input token coords (the SLat transformer grid)
    use_assembly = False            # the denoiser features are already contextualized; no assembly input

    def __init__(
        self,
        latent_channels: int = 1024,
        channels: int = 256,
        num_heads: int = 8,
        num_blocks: int = 2,
        n_labels: int = 6,
        mlp_ratio: float = 4.0,
        trunk_layers: int = 3,
        dropout: float = 0.1,
        use_fp16: bool = False,
    ):
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        self.use_fp16 = use_fp16
        self.dtype = torch.float16 if use_fp16 else torch.float32
        n_joint = len(JOINT_TYPES)

        self.proj_part = nn.Linear(latent_channels, channels)
        self.pos_embedder = AbsolutePositionEmbedder(channels)
        self.blocks = nn.ModuleList([PartBlock(channels, num_heads, mlp_ratio) for _ in range(num_blocks)])
        self.norm_out = LayerNorm32(channels, eps=1e-6)

        # shared trunk on the [mean || max] pooled part tokens
        trunk, d = [], channels * 2
        for _ in range(trunk_layers):
            trunk += [nn.Linear(d, channels), nn.SiLU(), nn.Dropout(dropout)]
            d = channels
        self.trunk = nn.Sequential(*trunk)

        # category / magnitude heads on the pooled feature
        self.head_joint = nn.Linear(channels, n_joint)
        self.head_label = nn.Linear(channels, n_labels)
        self.head_range = nn.Linear(channels, 2)
        # spatial heads by pointing: per-token scores give soft-argmax weights;
        # origin = weighted mean of the token positions, dir from the attention-pooled feature
        self.origin_score = nn.Linear(channels, 1)
        self.dir_score = nn.Linear(channels, 1)
        self.head_dir = nn.Linear(channels, 3)

        if use_fp16:
            self.convert_to_fp16()

    @property
    def device(self):
        return next(self.parameters()).device

    def convert_to_fp16(self) -> None:
        """Convert the torso (projection + blocks) to float16. LayerNorm32 and the output heads stay float32."""
        self.proj_part.apply(convert_module_to_f16)
        self.blocks.apply(convert_module_to_f16)

    def convert_to_fp32(self) -> None:
        self.proj_part.apply(convert_module_to_f32)
        self.blocks.apply(convert_module_to_f32)

    def _pos(self, coords: torch.Tensor) -> torch.Tensor:
        return self.pos_embedder(coords[:, 1:].float()).to(self.proj_part.weight.dtype)

    def _pool(self, part: sp.SparseTensor) -> torch.Tensor:
        """[mean || max] over each sample's tokens -> (B, 2 * channels)."""
        f = part.feats
        return torch.stack([
            torch.cat([f[part.layout[i]].mean(0), f[part.layout[i]].amax(0)])
            for i in range(part.shape[0])
        ])

    def _point(self, feats: torch.Tensor, positions: torch.Tensor, layout, B: int):
        """Soft-argmax pointing: per sample, softmax the per-token scores over its tokens and return
        (origin = sum w * position, dir_feat = sum w * feature)."""
        o_logit, d_logit = self.origin_score(feats).squeeze(-1), self.dir_score(feats).squeeze(-1)
        origins, dir_feats = [], []
        for i in range(B):
            sl = layout[i]
            wo = torch.softmax(o_logit[sl], 0)
            origins.append((wo[:, None] * positions[sl]).sum(0))
            wd = torch.softmax(d_logit[sl], 0)
            dir_feats.append((wd[:, None] * feats[sl]).sum(0))
        return torch.stack(origins), torch.stack(dir_feats)

    def _run_blocks(self, blocks: nn.ModuleList, part: sp.SparseTensor, *args) -> sp.SparseTensor:
        # float16 feeds flash-attn directly; float32 needs a bfloat16 autocast since flash-attn rejects float32
        if self.use_fp16:
            for block in blocks:
                part = block(part, *args)
        else:
            with torch.autocast('cuda', dtype=torch.bfloat16):
                for block in blocks:
                    part = block(part, *args)
        return part

    def _rest(self, part_latent: sp.SparseTensor) -> Tuple[dict, sp.SparseTensor]:
        """Rest-branch prediction and the part tokens after norm_out."""
        B = part_latent.shape[0]
        # voxel centers in the [-0.5, 0.5] object frame
        positions = (part_latent.coords[:, 1:].float() + 0.5) / self.pos_res - 0.5
        part = part_latent.replace(self.proj_part(part_latent.feats.type(self.dtype)) + self._pos(part_latent.coords))
        part = self._run_blocks(self.blocks, part)
        part = part.replace(self.norm_out(part.feats.float()))

        h = self.trunk(self._pool(part))                                       # pooled -> category / magnitude
        origin, dir_feat = self._point(part.feats, positions, part.layout, B)  # tokens -> pointing
        out = {
            'joint': self.head_joint(h),
            'label': self.head_label(h),
            'origin': origin,
            'dir': F.normalize(self.head_dir(dir_feat), dim=-1),
            'range': self.head_range(h),
        }
        return out, part

    def forward(self, part_latent: sp.SparseTensor, asm_latent: Optional[sp.SparseTensor] = None) -> dict:
        """
        Args:
            part_latent: denoiser bottleneck tokens, one batch entry per part (`drop_first_entries` of the SLat
                denoiser's features).
            asm_latent: not used (use_assembly is False); accepted for the calling convention.

        Returns:
            dict of per-part predictions: joint (K, n_joint), label (K, n_labels), origin (K, 3), dir (K, 3), range (K, 2).
        """
        return self._rest(part_latent)[0]


def snap_origin_to_aabb(origins: torch.Tensor, part: sp.SparseTensor,
                        apply_mask: torch.Tensor) -> torch.Tensor:
    """Project the (rotational) axis origin onto the part's AABB surface: the closest point on the box, pushed to the
    nearest face if it falls inside. Hinges lie on the part's bounding-box surface.

    Args:
        origins: (B, 3) predicted origins (normalized frame).
        part: the part SparseTensor on the RES grid (coords give the per-part voxel extent).
        apply_mask: (B,) bool, snap only these (e.g. revolute / continuous).
    """
    norm = (part.coords[:, 1:].float() + 0.5) / RES - 0.5
    out = origins.clone()
    for i in range(part.shape[0]):
        if not bool(apply_mask[i]):
            continue
        seg = norm[part.layout[i]]
        lo, hi = seg.min(0).values, seg.max(0).values
        o = origins[i]
        c = torch.clamp(o, lo, hi)
        if torch.allclose(c, o):                       # inside the box -> nearest face
            d = torch.cat([o - lo, hi - o])            # 6 face distances
            k = int(d.argmin())
            c = o.clone()
            c[k % 3] = lo[k] if k < 3 else hi[k - 3]
        out[i] = c
    return out


def rotational_mask(joint_ids: torch.Tensor) -> torch.Tensor:
    """(B,) bool: which joints are rotational (revolute / continuous)."""
    m = torch.zeros_like(joint_ids, dtype=torch.bool)
    for j in _ROT_IDS:
        m |= joint_ids == j
    return m


# --------------------------------------------------------------------------- losses
def articulation_loss(pred: dict, tgt: dict, weights: dict = None) -> Tuple[torch.Tensor, dict]:
    """Rest-branch loss: one uniform sign-sensitive loss per parameter; the geometric terms (origin / dir / range) are
    masked to movable parts. The codec canonicalizes the direction sign, so 1 - cos is a consistent target.

    tgt keys (batched): joint (B,) long, label (B,) long (-1 = ignore), origin (B, 3), dir (B, 3), range (B, 2),
    movable (B,) float.
    """
    w = {'joint': 1.0, 'label': 1.0, 'origin': 1.0, 'dir': 1.0, 'range': 1.0, **(weights or {})}
    mov = tgt['movable']
    denom = mov.sum().clamp_min(1.0)

    l_joint = F.cross_entropy(pred['joint'], tgt['joint'])
    l_label = F.cross_entropy(pred['label'], tgt['label'], ignore_index=-1)
    l_origin = ((pred['origin'] - tgt['origin']).pow(2).sum(-1) * mov).sum() / denom
    l_dir = ((1 - (pred['dir'] * tgt['dir']).sum(-1)) * mov).sum() / denom
    l_range = ((pred['range'] - tgt['range']).pow(2).sum(-1) * mov).sum() / denom

    total = (w['joint'] * l_joint + w['label'] * l_label + w['origin'] * l_origin
             + w['dir'] * l_dir + w['range'] * l_range)
    terms = {'loss': total.item(), 'joint': l_joint.item(), 'label': l_label.item(),
             'origin': l_origin.item(), 'dir': l_dir.item(), 'range': l_range.item()}
    return total, terms
