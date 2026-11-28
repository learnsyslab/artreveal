"""Part order and whole-object entry of the part sequences the flow models denoise."""
from typing import *

import torch


def part_order_key(coords: torch.Tensor) -> tuple:
    """Part order key (bounding-box minimum, compared as (z, y, x)) in the z-up, -y-front grid: bottom-up (min z), then
    back-to-front (min y; front is -y), then left-to-right (min x). The part position embedding rows of the flow model
    learned this order (row 0 = whole object, rows 1..K = parts), so the pipeline sorts its parts the same way and
    maps back with `part_instances`."""
    mn = coords.min(0).values.tolist()
    return (mn[2], mn[1], mn[0])


def stitch_whole_object(coords_list: List[torch.Tensor], feats_list: List[torch.Tensor]):
    """Union of the parts: unique coords, mean feats on duplicates. This is the whole-object entry; the
    interior-removed assembly latent would miss hidden drawers."""
    coords = torch.cat(coords_list)
    feats = torch.cat(feats_list)
    uniq, inv = torch.unique(coords, dim=0, return_inverse=True)
    summed = torch.zeros(len(uniq), feats.shape[1], dtype=feats.dtype).index_add_(0, inv, feats)
    count = torch.zeros(len(uniq), dtype=feats.dtype).index_add_(0, inv, torch.ones(len(inv), dtype=feats.dtype))
    return uniq, summed / count[:, None]
