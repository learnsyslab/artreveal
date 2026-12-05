"""Parts hidden at rest of a dataset root: movable parts that no rest-state conditioning render shows.

A rest photo yields no mask, hence no slot, for such a part, so the rest-state datasets drop it from the object.
"""
import os
import json
import glob
from typing import Dict, Set, Iterable, Sequence

import numpy as np

DEFAULT_JSON = 'enclosed_parts_300px.json'


def _part_labels(root: str, key: str) -> Dict[int, str]:
    p = os.path.join(root, 'raw', key.replace('__', os.sep), 'parts', 'articulation.json')
    try:
        return {int(i): str(v.get('label', '')) for i, v in json.load(open(p))['instances'].items()}
    except Exception:
        return {}


def load_hidden_parts(root: str, metadata, min_px: int = 300, exclude_labels: Iterable[str] = ('knob',),
                      knob_min_px: int = 120, json_name: str = DEFAULT_JSON,
                      cond_subdir: str = 'renders_cond') -> Dict[str, Set[int]]:
    """{assembly_key: {instance ids}} of the movable parts hidden at rest of one root. Computes and caches the json if missing.

    Two-tier threshold. An ordinary part is hidden at rest when its mask covers fewer than `min_px` pixels in every
    conditioning view. A part whose label is in `exclude_labels` (knobs) is small by nature, so `min_px` would drop knobs
    a photo does show; it uses `knob_min_px` instead. Measured knob visibility is bimodal with an empty band between 80
    and 161 px (knobs at the voxel-resolution floor or sealed in interior compartments below it, product knobs, dials
    and tap handles above it); any value in that band gives the same split, and 120 sits mid-gap.

    The cached json holds the final set (the label rule is applied when it is computed, not when it is read).

    Args:
        root: dataset root
        metadata: the root's metadata frame; only read when the json has to be computed
        min_px: pixel threshold of ordinary parts
        exclude_labels: labels that use `knob_min_px` instead of `min_px`
        knob_min_px: pixel threshold of the `exclude_labels` parts
        json_name: cache file name under `root` ({key: [instance, ...]})
        cond_subdir: rest-state render folder whose `seg` maps are measured
    """
    path = os.path.join(root, json_name)
    if os.path.exists(path):
        raw = json.load(open(path))
    else:
        from PIL import Image
        soft = set(exclude_labels or ())
        parts = metadata[~metadata['is_assembly']]
        raw = {}
        for key, df in parts.groupby('assembly_key'):
            sd = os.path.join(root, cond_subdir, key, 'seg')
            if not os.path.isdir(sd):
                continue
            segs = [np.array(Image.open(f)) for f in sorted(glob.glob(os.path.join(sd, '*.png')))]
            if not segs:
                continue
            labels = _part_labels(root, key) if soft else {}
            hid = []
            for _, r in df.iterrows():
                if str(r.get('joint_type', 'fixed')) in ('fixed', '', 'nan'):
                    continue
                inst = int(r['instance'])
                thr = knob_min_px if labels.get(inst, '') in soft else min_px
                m = int(r['mask_value'])
                if max(int((s == m).sum()) for s in segs) < thr:
                    hid.append(inst)
            if hid:
                raw[key] = hid
        json.dump(raw, open(path, 'w'), indent=0)
    return {key: {int(i) for i in insts} for key, insts in raw.items() if insts}


def hidden_parts_all_roots(roots: Sequence[str], min_px: int = 300) -> Dict[str, Set[int]]:
    """Born-hidden parts merged over every root ({key: {instance}}; keys are unique across roots). Each root contributes
    its own cached list, computed from its own metadata if missing."""
    import pandas as pd
    out: Dict[str, Set[int]] = {}
    for r in roots:
        meta = None if os.path.exists(os.path.join(r, DEFAULT_JSON)) else pd.read_csv(os.path.join(r, 'metadata.csv'))
        out.update(load_hidden_parts(r, meta, min_px))
    return out
