"""Articulation parameter codec: `articulation.json` part entries <-> the target tensors of the articulation head."""

from typing import *
import numpy as np

RES = 64                                         # SLAT voxel grid resolution
JOINT_TYPES = ['fixed', 'revolute', 'prismatic', 'continuous']
# The label vocabulary is fixed here: class id = index. It is never derived from metadata.csv at run time, where a
# change of the label set would silently shift the ids.
V2_LABEL_VOCAB = ['base', 'door', 'drawer', 'shelf', 'tray', 'knob']     # part labels from the PartNet-Mobility part names
ROTATIONAL = {'revolute', 'continuous'}          # range stored in degrees
MOVABLE = {'revolute', 'prismatic', 'continuous'}  # parts with a joint axis
_DEG = 180.0                                      # rotational range scale (deg -> [0,~]/180)


def resolve_label_vocab(label_vocab, metadata=None) -> List[str]:
    """Explicit vocabulary (list) or the name 'v2'; None -> V2 with a warning. If `metadata` is given, every part
    label in it must be in the vocabulary (loud failure instead of silently shifted class ids)."""
    if label_vocab is None:
        import warnings; warnings.warn('label_vocab not set; using V2_LABEL_VOCAB -- set dataset.args.label_vocab explicitly')
        vocab = list(V2_LABEL_VOCAB)
    elif isinstance(label_vocab, str):
        vocab = list({'v2': V2_LABEL_VOCAB}[label_vocab.lower()])
    else:
        vocab = list(label_vocab)
    if metadata is not None:
        present = set(metadata[~metadata['is_assembly']]['label'].dropna().unique().tolist())
        missing = sorted(present - set(vocab))
        if missing:
            raise ValueError(f'labels {missing} in metadata.csv are not in label_vocab {vocab}')
    return vocab


def encode(instance: dict, label_vocab: List[str]) -> dict:
    """`articulation.json` entry -> target dict (numpy), with a validity flag.

    An instance entry (one part):
        {"label": "door", "joint_type": "revolute",
         "axis_origin": [x,y,z] | null, "axis_direction": [x,y,z] | null, "range": [lo, hi] | null}
    axis_origin lives in the normalized [-0.5, 0.5] object frame, the same frame as the SLat voxel coords (grid index c
    sits at (c + 0.5) / RES - 0.5). Rotational joints (revolute, continuous) store the range in degrees, prismatic in
    normalized length; rotational ranges are scaled by 1/180 so a plain L2 is not dominated by the degree scale
    (revolute [0, 90] -> [0, 0.5], continuous [0, 360] -> [0, 2]). Axis and range are defined only for movable parts.

    Returns:
        joint   : int class id into JOINT_TYPES
        label   : int class id into label_vocab (-1 if unknown / out-of-vocab)
        origin  : (3,) axis origin in the normalized frame (zeros if not movable)
        dir     : (3,) unit axis direction      ([0,0,1] if not movable)
        range   : (2,) scaled motion range      (zeros if not movable)
        movable : 1.0 for revolute/prismatic/continuous else 0.0
    """
    jt = instance['joint_type']
    movable = jt in MOVABLE

    o = np.asarray(instance.get('axis_origin') or [0.0, 0.0, 0.0], np.float64)

    u = np.asarray(instance.get('axis_direction') or [0.0, 0.0, 1.0], np.float64)
    n = np.linalg.norm(u)
    u = u / n if n > 1e-9 else np.array([0.0, 0.0, 1.0])

    lo, hi = instance.get('range') or [0.0, 0.0]
    if jt in ROTATIONAL:
        # Canonicalize the (u, range) sign ambiguity: a hinge (u,[lo,hi]) is the
        # SAME motion as (-u,[-lo,-hi]). dataset_pm stores ~37% of revolute joints
        # with a NEGATIVE opening (hi<0); flip those so hi>0 always. Then u alone
        # consistently encodes the swing direction (~97% outward), giving a clean
        # target for PACt's sign-sensitive direction loss.
        if hi < 0:
            u = -u
            lo, hi = -lo, -hi
        lo, hi = lo / _DEG, hi / _DEG
    elif jt == 'prismatic' and hi < 0:
        # Same sign ambiguity for slides: (u, [lo, hi]) == (-u, [-lo, -hi]). dataset_pm stores 23 of 66 sliding doors,
        # 46 of 3923 drawers and 3 of 13 trays with a negative range, so without this the direction target pointed against
        # the real motion for a third of the sliding doors.
        # After the flip u is the opening direction for every prismatic joint.
        u = -u
        lo, hi = -lo, -hi

    lbl = instance.get('label')
    return {
        'joint': JOINT_TYPES.index(jt),
        'label': label_vocab.index(lbl) if lbl in label_vocab else -1,
        'origin': o,
        'dir': u,
        'range': np.array([lo, hi], np.float64),
        'movable': float(movable),
    }


def decode(joint: int, label: int, origin, direction, rng, label_vocab: List[str],
           snap_axis: bool = False) -> dict:
    """Head predictions (already argmax'd for the class ids) -> `articulation.json`
    entry. Inverse of `encode`: un-scales rotational ranges and re-normalizes the
    axis. Fixed parts get null axis/range, matching the dataset format.

    snap_axis: snap the (rotational) axis direction to the nearest signed canonical
    world axis (one-hot ±x/±y/±z), matching PAct's `is_trick_dir` post-process.
    PartNet-Mobility hinges are almost always axis-aligned, so this is a strong
    prior that cleans up the regressed direction."""
    jt = JOINT_TYPES[int(joint)]
    movable = jt in MOVABLE

    if not movable:
        return {'label': label_vocab[int(label)] if 0 <= int(label) < len(label_vocab) else 'base',
                'joint_type': jt, 'axis_origin': None, 'axis_direction': None, 'range': None}

    u = np.asarray(direction, np.float64)
    n = np.linalg.norm(u)
    u = u / n if n > 1e-9 else np.array([0.0, 0.0, 1.0])
    if snap_axis and jt in ROTATIONAL:
        k = int(np.argmax(np.abs(u)))
        s = np.sign(u[k]) or 1.0
        u = np.zeros(3); u[k] = s

    lo, hi = float(rng[0]), float(rng[1])
    if jt in ROTATIONAL:
        lo, hi = lo * _DEG, hi * _DEG

    return {
        'label': label_vocab[int(label)] if 0 <= int(label) < len(label_vocab) else jt,
        'joint_type': jt,
        'axis_origin': [float(x) for x in origin],
        'axis_direction': [float(x) for x in u],
        'range': [lo, hi],
    }
