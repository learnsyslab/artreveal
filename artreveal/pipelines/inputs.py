"""Photo inputs of the pipeline, prepared the way the training data was made."""
from typing import *

import numpy as np
import torch
from PIL import Image

from ..utils.image_utils import crop_box


def load_cond_npz(path: str):
    """-> (rgb (H, W, 3) uint8, list of (H, W) bool part masks, object mask (H, W) bool or None).

    A `cond.npz` holds `rgb` (H, W, 3) uint8, `masks` (P, H, W) bool part masks (slot order), `object_mask` (H, W) bool
    and `has_objmask`.
    """
    d = np.load(path)
    masks = [m for m in d['masks']]
    object_mask = d['object_mask'] if bool(d['has_objmask']) else None
    return d['rgb'], masks, object_mask


def build_cond_and_masks(rgb: np.ndarray, masks, image_size: int = 518, foreground: Optional[np.ndarray] = None):
    """Crop to the object (bbox x 1.2), black out the background, resize. `foreground` defaults to the union of the part
    masks. Returns (image (3, S, S) in [0, 1], part masks (P, S, S) float)."""
    masks = list(masks)
    fg = foreground if foreground is not None else np.any(masks, axis=0)
    box = tuple(crop_box(fg))

    img = Image.fromarray(rgb).convert('RGB').crop(box).resize((image_size, image_size), Image.Resampling.LANCZOS)
    alpha = Image.fromarray((fg * 255).astype(np.uint8)).crop(box).resize((image_size, image_size), Image.Resampling.NEAREST)
    rgb_t = torch.tensor(np.array(img)).permute(2, 0, 1).float() / 255.0
    alpha_t = torch.tensor(np.array(alpha)).float() / 255.0
    cond = rgb_t * alpha_t.unsqueeze(0)

    part_masks = []
    for mk in masks:
        pm = Image.fromarray((mk * 255).astype(np.uint8)).crop(box).resize((image_size, image_size), Image.Resampling.NEAREST)
        part_masks.append(torch.tensor(np.array(pm) > 127).float())
    return cond, torch.stack(part_masks)


def load_photo(path: str):
    """cond.npz -> (image (3, 518, 518), part masks (P, 518, 518))."""
    rgb, ms, om = load_cond_npz(path)
    return build_cond_and_masks(rgb, ms, foreground=om)
