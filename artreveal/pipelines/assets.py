"""An asset from one photo, and its export: the steps `inference.py generate` and the update session share."""
import json
import os
from typing import *

import numpy as np
import torch

from .artreveal import MIN_MASK_PX


def snap_joint(j: Optional[dict], occ64: Optional[np.ndarray]) -> Optional[dict]:
    """A joint snapped to the grid: the direction to the nearest grid axis (sign kept); a revolute origin moves onto the
    part, through its center if the part is thinnest along the axis (a knob or dial turning in place), else onto the
    nearest edge of its bounding box (a door or flap hinge)."""
    if not j or j.get('joint_type') in (None, 'fixed') or j.get('axis_direction') is None:
        return j
    j = dict(j); d = np.asarray(j['axis_direction'], float); k = int(np.argmax(np.abs(d)))
    nd = np.zeros(3); nd[k] = np.sign(d[k]); j['axis_direction'] = nd.tolist()
    if j['joint_type'] == 'revolute' and j.get('axis_origin') is not None and occ64 is not None and occ64.any():
        c = (np.argwhere(occ64) + 0.5) / 64 - 0.5; lo, hi = c.min(0) - 0.5 / 64, c.max(0) + 0.5 / 64
        o = np.asarray(j['axis_origin'], float).copy(); ext = hi - lo
        spins = ext[k] <= ext.min() + 1e-6
        for q in range(3):
            if q != k:
                if spins:
                    o[q] = (lo[q] + hi[q]) / 2
                else:
                    o[q] = lo[q] if abs(o[q] - lo[q]) <= abs(o[q] - hi[q]) else hi[q]
        j['axis_origin'] = o.tolist()
    return j


def generate_asset(pipe, image: torch.Tensor, masks: torch.Tensor, *, seed: int = 0, snap: bool = False, **kw) -> dict:
    """The asset A from a photo: image (3, 518, 518), masks (n_slots, 518, 518) indexed by slot. Slots whose mask covers
    fewer than MIN_MASK_PX pixels are left out; `snap`: joints snapped to the grid (`snap_joint`). kw: sampling options
    of `ArtRevealPipeline.generate`. Returns `generate`'s output with `slots` restricted to the generated parts."""
    vis = [k for k in range(masks.shape[0]) if masks[k].sum() >= MIN_MASK_PX]
    A = pipe.generate(image, masks[vis], vis, seed=seed, **kw)
    A = dict(A, slots=[s for s in A['slots'] if s in A['parts']])
    if snap:
        A['joints'] = {i: snap_joint(j, A['parts'][i]['occ64'] if i in A['parts'] else None) for i, j in A['joints'].items()}
    return A


def export_glbs(pipe, slat, slots, out_dir, prefix, simplify, texture_size, bake_steps: int = 2500, cumesh: bool = False):
    """Textured part GLBs (opt texture bake, `bake_steps` optimization steps; `cumesh`: simplification and UV unwrap on
    the GPU). A part whose decoded mesh is empty gets no GLB. Returns the empty slots."""
    from ..utils import postprocessing_utils
    d = pipe.decode(slat)
    keep = [j for j in range(len(slots)) if len(d['mesh'][j].faces) > 0]
    with torch.enable_grad():                                             # the texture bake is an optimization
        glbs = postprocessing_utils.to_glb_batched([d['gaussian'][j] for j in keep], [d['mesh'][j] for j in keep],
                                                   simplify=simplify, fill_holes=False, texture_size=texture_size,
                                                   bake_steps=bake_steps, cumesh=cumesh, verbose=False)
    for j, glb in zip(keep, glbs):
        glb.export(os.path.join(out_dir, f'{prefix}part{slots[j]}.glb'))
    return [int(slots[j]) for j in range(len(slots)) if j not in keep]


def write_asset(pipe, A: dict, out: str, frame: str = 'rest', tag: str = 'A', *, simplify: float = 0.95, texture_size: int = 1024,
                bake_steps: int = 2500, cumesh: bool = False):
    """The asset A as one stage of a run's output: <out>/<tag>/part<slot>.glb, articulation.json, occupancy.npz, and
    <out>/result.json listing the stage (the layout `scripts/export_urdf.py` reads). Returns the empty slots."""
    d = os.path.join(out, tag); os.makedirs(d, exist_ok=True)
    for f in os.listdir(d):                                              # part files of an earlier run into the same folder
        if f.startswith('part') and f.endswith('.glb'):
            os.remove(os.path.join(d, f))
    empty = export_glbs(pipe, pipe.asset_slat(A), A['slots'], d, '', simplify, texture_size, bake_steps, cumesh)
    np.savez_compressed(os.path.join(d, 'occupancy.npz'), **{str(i): A['parts'][i]['occ64'] for i in A['slots']})
    json.dump(dict(frame=frame, parts=A['slots'], joints={str(k): v for k, v in A['joints'].items()}, empty_parts=empty),
              open(os.path.join(d, 'articulation.json'), 'w'), indent=2, default=str)
    json.dump(dict(sequence=None, stages=[dict(tag=tag, frame=frame, dir=tag)], registration=None),
              open(os.path.join(out, 'result.json'), 'w'), indent=2)
    return empty
