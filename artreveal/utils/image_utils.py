"""Image preprocessing shared by the inputs and the camera code."""
import numpy as np


def crop_box(foreground: np.ndarray):
    """Square crop of the conditioning image around a foreground mask (bbox x 1.2), as the image preprocessing does."""
    ys, xs = foreground.nonzero()
    x1, y1, x2, y2 = xs.min(), ys.min(), xs.max(), ys.max()
    hs = max(x2 - x1, y2 - y1) / 2 * 1.2; cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    return [int(cx - hs), int(cy - hs), int(cx + hs), int(cy + hs)]
