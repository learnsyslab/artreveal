"""ArtReveal pipeline: articulated asset generation from a photo."""
from typing import *
import os
import json

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms

from .base import Pipeline
from .. import models
from ..modules import sparse as sp
from ..models.slat_flow import split_parts, drop_first_entries
from ..models.articulation_head import snap_origin_to_aabb, rotational_mask
from ..utils.part_layout import part_order_key
from ..utils import articulation as _art
from ..utils.lora import merge_state_dict

CFG_INTERVAL = (0.5, 1.0)
MIN_MASK_PX = 150                    # a slot is present in a photo when its mask covers at least this many pixels
DECODE_MAX_ROWS = 60000              # decoder batch limit (spconv's int32 index ceiling in the mesh decoder)


def t_nodes(steps: int) -> np.ndarray:
    """Euler time nodes of the TRELLIS schedule, t' = 3t / (1 + 2t)."""
    t = np.linspace(1, 0, steps + 1)
    return 3.0 * t / (1 + 2.0 * t)


def _accepts(net, name: str) -> bool:
    """True if net.forward takes keyword `name` (walks the MRO past the elastic wrapper's *args / **kwargs forward)."""
    import inspect
    for c in type(net).__mro__:
        f = c.__dict__.get('forward')
        if f is not None and name in inspect.signature(f).parameters:
            return True
    return False


def decode_joints(pred: dict, slat_parts: sp.SparseTensor, vocab: List[str], snap_axis: bool = False) -> List[dict]:
    """Head outputs (P, ...) -> one joint dict per part (articulation.json entries)."""
    joint = pred['joint'].argmax(-1); label = pred['label'].argmax(-1)
    origin = snap_origin_to_aabb(pred['origin'].float(), slat_parts, rotational_mask(joint)).cpu().numpy()
    joint, label = joint.cpu().numpy(), label.cpu().numpy()
    dirs, rng = pred['dir'].float().cpu().numpy(), pred['range'].float().cpu().numpy()
    return [_art.decode(joint[j], label[j], origin[j], dirs[j], rng[j], vocab, snap_axis=snap_axis) for j in range(len(joint))]



def config_file(folder: str):
    """The model configuration in a folder: config.json (what the Hub counts downloads by), else pipeline.json, else None."""
    for name in ('config.json', 'pipeline.json'):
        if os.path.exists(os.path.join(folder, name)):
            return os.path.join(folder, name)
    return None

class ArtRevealPipeline(Pipeline):
    """Generation of articulated assets (rest photo + part masks -> asset A).

        SS flow    all parts of the object jointly: noise (P, 8, 16^3) -> per-part occupancy (decoded to 64^3)
        SLat flow  one sequence [whole object | parts in `part_order_key` order]: noise -> per-part structured latents
        head       on the last-step SLat features of each part -> joint type, label, axis, origin, range
    Sampling follows TRELLIS: Euler steps on `t_nodes`, classifier-free guidance for t in CFG_INTERVAL, the
    unconditional pass with a zero image condition.

    Models: 'ss_flow_model', 'slat_flow_model', 'articulation_head' (ours), 'ss_dec', 'ss_enc', 'slat_dec_mesh',
    'slat_dec_gs' (TRELLIS), 'image_cond_model' (DINOv2).
    """

    def __init__(self, models: dict = None, slat_normalization: dict = None, label_vocab: Optional[List[str]] = None,
                 image_cond_model: str = 'dinov2_vitl14_reg'):
        if models is None:
            return
        super().__init__(models)
        self.slat_normalization = slat_normalization
        self.label_vocab = list(label_vocab or [])
        self._init_image_cond_model(image_cond_model)

    # ------------------------------------------------------------------------------------------- construction
    @classmethod
    def from_pretrained(cls, path: str) -> 'ArtRevealPipeline':
        """Load from a local folder or a Hugging Face repo holding config.json (or pipeline.json) and the weights it names."""
        if config_file(path) is None:
            from huggingface_hub import snapshot_download
            path = snapshot_download(path)
        args = json.load(open(config_file(path)))['args']

        def _load(spec):
            m = getattr(models, spec['name'])(**spec['args'])
            m.load_state_dict(merge_state_dict(torch.load(os.path.join(path, spec['weights']), map_location='cpu',
                                                          weights_only=True)))
            m = m.cuda().eval()
            if hasattr(m, 'convert_to_fp16'):
                m.convert_to_fp16()
            return m

        d = args['decoders']
        m = {k: _load(args[k]) for k in ('ss_flow_model', 'slat_flow_model', 'articulation_head')}
        m.update({k: models.from_pretrained(d[k]).cuda().eval() for k in ('ss_dec', 'ss_enc', 'slat_dec_mesh', 'slat_dec_gs')})
        return cls(models=m, slat_normalization=args['slat_normalization'],
                                 label_vocab=_art.resolve_label_vocab(args['label_vocab']),
                                 image_cond_model=args.get('image_cond_model', 'dinov2_vitl14_reg'))

    def _init_image_cond_model(self, name: str):
        dino = torch.hub.load('facebookresearch/dinov2', name, pretrained=True).eval()
        self.models['image_cond_model'] = dino.cuda()
        self.image_cond_model_transform = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    @torch.no_grad()
    def encode_image(self, image: torch.Tensor) -> torch.Tensor:
        """(B, 3, 518, 518) in [0, 1] -> layer-normed DINOv2 patch tokens, as in training."""
        image = self.image_cond_model_transform(image.cuda())
        feats = self.models['image_cond_model'](image, is_training=True)['x_prenorm']
        return F.layer_norm(feats, feats.shape[-1:])

    @property
    def _slat_mean_std(self):
        mean = torch.tensor(self.slat_normalization['mean']).cuda()[None]
        std = torch.tensor(self.slat_normalization['std']).cuda()[None]
        return mean, std

    # ------------------------------------------------------------------------------------------- generation
    @torch.no_grad()
    def generate(self, image: torch.Tensor, masks: torch.Tensor, slots: Sequence[int], *, steps: int = 25,
                 ss_cfg: float = 7.0, slat_cfg: float = 3.0, agg_last: int = 1, seed: int = 0,
                 ss_steps: Optional[int] = None, slat_steps: Optional[int] = None) -> dict:
        """Asset A from a rest photo.

        Args:
            image: (3, 518, 518) photo; masks: (P, 518, 518) part masks; slots: the slot id of each mask.
            agg_last: the head reads the SLat features averaged over the last `agg_last` steps.
            ss_steps, slat_steps: sampling steps of the sparse-structure and the SLat stage (None: `steps`).
        Returns:
            dict(parts={slot: dict(z, occ64, coords, feats_norm)}, joints={slot: joint}, slots=[slots in sequence
            order], body_last (last-step part features), slat_parts).
        """
        ss_net, slat_den, head = self.models['ss_flow_model'], self.models['slat_flow_model'], self.models['articulation_head']
        torch.manual_seed(seed); np.random.seed(seed)
        P = masks.shape[0]; m = masks.float().cuda()
        ns, nl = ss_steps or steps, slat_steps or steps; ts, tl = t_nodes(ns), t_nodes(nl)
        tok = self.encode_image(image[None].cuda()); neg = torch.zeros_like(tok)
        rk = dict(region=torch.zeros(P, 1, 16, 16, 16, device='cuda')) if _accepts(ss_net, 'region') else {}
        x = torch.randn(P, 8, 16, 16, 16, device='cuda')
        for i in range(ns):
            t, tp = float(ts[i]), float(ts[i + 1]); tt = torch.full((P,), t * 1000, device='cuda')
            v = ss_net(x, tt, tok, part_mask=m, num_parts=P, **rk)
            if CFG_INTERVAL[0] <= t <= CFG_INTERVAL[1]:
                v = (1 + ss_cfg) * v - ss_cfg * ss_net(x, tt, neg, part_mask=m, num_parts=P, **rk)
            x = x - (t - tp) * v
        z = x
        occ = (self.models['ss_dec'](z.cuda())[:, 0] > 0)
        keep = [i for i in range(P) if occ[i].any()]
        cl0 = [torch.argwhere(occ[i]).int().cpu() for i in keep]
        order = sorted(range(len(cl0)), key=lambda k: part_order_key(cl0[k]))
        cl = [torch.unique(cl0[k], dim=0) for k in order]; whole = torch.unique(torch.cat(cl), dim=0)
        entries = [whole] + cl; layouts, s0 = [], 0
        for c in entries:
            layouts.append(slice(s0, s0 + len(c))); s0 += len(c)
        coords = torch.cat([torch.cat([torch.zeros(len(c), 1, dtype=torch.int32), c], 1) for c in entries]).cuda()
        mk = m[keep]; pmasks = torch.cat([m.amax(0, keepdim=True), mk[order]], 0)
        base_t = sp.SparseTensor(coords=coords, feats=torch.zeros(len(coords), 8, device='cuda')); base_t._shape = torch.Size([1, 8])
        kw = dict(part_layouts=[layouts], part_masks=pmasks)
        tokS = self.encode_image(image[None].cuda()); negS = torch.zeros_like(tokS)
        sample = torch.randn(len(coords), 8, device='cuda'); agg, n_agg, body = None, 0, None
        for i in range(nl):
            t, tp = float(tl[i]), float(tl[i + 1]); tt = torch.full((1,), t * 1000, device='cuda'); xs = base_t.replace(sample)
            v, body = slat_den(xs, tt, tokS, return_features=True, **kw); v = v.feats
            if CFG_INTERVAL[0] <= t <= CFG_INTERVAL[1]:
                v = (1 + slat_cfg) * v - slat_cfg * slat_den(xs, tt, negS, **kw).feats
            sample = sample - (t - tp) * v
            if i >= nl - agg_last:
                agg = body.feats.float().clone() if agg is None else agg + body.feats.float(); n_agg += 1
        mean, std = self._slat_mean_std
        slat = base_t.replace(sample * std + mean)
        slat_parts = split_parts(slat, [layouts], drop_first=True)
        body_agg = drop_first_entries(body.replace((agg / n_agg).type(body.feats.dtype)), [layouts])
        body_last = drop_first_entries(body, [layouts])
        joints_l = decode_joints(head(body_agg), slat_parts, self.label_vocab)
        parts, joints, seq = {}, {}, []
        for j, k in enumerate(order):
            i = keep[k]; s = int(slots[i]); sl = layouts[j + 1]; seq.append(s)
            parts[s] = dict(z=z[i].float().cpu(), occ64=occ[i].cpu().numpy(), coords=cl[j].int(), feats_norm=sample[sl].float().cpu())
            joints[s] = joints_l[j]
        return dict(parts=parts, joints=joints, slots=seq, body_last=body_last, slat_parts=slat_parts)

    # ------------------------------------------------------------------------------------------- decoding
    @torch.no_grad()
    def decode(self, slat: sp.SparseTensor, max_rows: int = DECODE_MAX_ROWS) -> dict:
        """Per-part meshes and Gaussians, decoded in groups of whole parts of at most `max_rows` rows."""
        b = slat.coords[:, 0]; n = int(b.max()) + 1; sizes = torch.bincount(b, minlength=n).tolist()
        groups, cur, rows = [], [], 0
        for i, m in enumerate(sizes):
            if cur and rows + m > max_rows:
                groups.append(cur); cur, rows = [], 0
            cur.append(i); rows += m
        groups.append(cur)
        out = {'mesh': [], 'gaussian': []}
        for g in groups:
            sel = (b >= g[0]) & (b <= g[-1])
            c = slat.coords[sel].clone(); c[:, 0] -= g[0]
            st = sp.SparseTensor(coords=c.contiguous(), feats=slat.feats[sel])
            out['mesh'] += list(self.models['slat_dec_mesh'](st)); out['gaussian'] += list(self.models['slat_dec_gs'](st))
        return out

    @torch.no_grad()
    def warmup(self) -> float:
        """Decode a small dummy structured latent once, so the first real decode does not pay the one-off cost of the
        mesh decoder's first call (spconv picks its kernels then, ~9 s). Call once after loading, e.g. at server start.
        Returns the seconds it took."""
        import time
        t = time.perf_counter(); mean, _ = self._slat_mean_std
        g = torch.stack(torch.meshgrid(*[torch.arange(28, 36)] * 3, indexing='ij'), -1).reshape(-1, 3).int()
        c = torch.cat([torch.zeros(len(g), 1, dtype=torch.int32), g], 1).cuda().contiguous()
        self.decode(sp.SparseTensor(coords=c, feats=mean.reshape(1, -1).expand(len(c), -1).float().cuda().contiguous()))
        torch.cuda.synchronize(); return time.perf_counter() - t

    def asset_slat(self, asset: dict) -> sp.SparseTensor:
        """A's per-part structured latents (denormalized), one batch entry per slot in `asset['slots']`."""
        mean, std = self._slat_mean_std
        ia = asset['slots']; P = asset['parts']
        cs = [torch.cat([torch.full((len(P[i]['coords']), 1), j, dtype=torch.int32), P[i]['coords']], 1) for j, i in enumerate(ia)]
        fs = [P[i]['feats_norm'] * std.cpu() + mean.cpu() for i in ia]
        return sp.SparseTensor(coords=torch.cat(cs).contiguous().cuda(), feats=torch.cat(fs).float().cuda())
