"""Helpers of the Fig. 5-8 scripts. Colours, cluster matching and rendering come from fig4/fig4_common.py.

Revision 1's panels (<figure>/r1_panels/, one pixel per superpixel, taken from the published PDFs) can be crops of the
superpixel grid with a margin of a few pixels. place() finds the crop, so that a new panel covers exactly the same window and
can replace the old one in the layout.
"""
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, 'fig4'), HERE]
import fig4_common as f4  # noqa: E402

Image.MAX_IMAGE_PIXELS = None


def small_he(path, shape, f=16):
    """H&E averaged to one pixel per superpixel."""
    im = Image.open(path)
    w, h = im.size
    if path.endswith(('.jpg', '.jpeg')):
        im.draft('RGB', (w // f, h // f))
    a = np.asarray(im.convert('RGB').reduce(max(round(f / round(w / im.size[0])), 1)))[:shape[0], :shape[1]]
    out = np.full(shape + (3,), 255, np.uint8)
    out[:a.shape[0], :a.shape[1]] = a
    return out


def read(path):
    return np.array(Image.open(path).convert('RGB'))


def turbo_levels(a, max_dist=30):
    """turbo level (0-255) of every pixel, and whether its colour is a turbo colour at all (not H&E or white)."""
    t = f4.TURBO.astype(int)
    u, inv = np.unique(a.reshape(-1, 3).astype(int), axis=0, return_inverse=True)
    lev, dist = [], []
    for c in np.array_split(u, len(u) // 5000 + 1):
        d = ((c[:, None] - t[None]) ** 2).sum(-1)
        lev.append(d.argmin(1))
        dist.append(d.min(1))
    inv = inv.reshape(-1)
    return np.concatenate(lev)[inv].reshape(a.shape[:2]), np.concatenate(dist)[inv].reshape(a.shape[:2]) < max_dist ** 2


def cluster_labels(a, palette):
    """cluster number (0-) of every pixel of a published cluster panel, -1 outside."""
    lab = np.full(a.shape[:2], -1)
    for i, c in enumerate(f4.R1_RGB[palette]):
        lab[(a == c).all(-1)] = i
    assert ((lab >= 0) | (a >= 250).all(-1)).mean() > 0.999, 'cluster colours not recognised'
    return lab


def place(fg, mask):
    """(row, col) on the superpixel grid of the first pixel of a published panel with foreground fg, and the agreement."""
    from scipy.signal import fftconvolve
    a, b = fg.astype(np.float32) - 0.5, mask.astype(np.float32) - 0.5
    pad = 40
    b = np.pad(b, pad, constant_values=-0.5)
    grow = [(0, max(0, a.shape[i] + 2 * pad - b.shape[i])) for i in (0, 1)]
    b = np.pad(b, grow, constant_values=-0.5)
    c = fftconvolve(b, a[::-1, ::-1], 'valid')
    r, k = np.unravel_index(int(c.argmax()), c.shape)
    return int(r) - pad, int(k) - pad, float(c.max() / a.size * 2 + 0.5)


def window(x, r, c, shape, fill):
    """x[r:r + h, c:c + w]; parts outside x get fill."""
    out = np.full(tuple(shape) + x.shape[2:], fill, x.dtype)
    r0, c0 = max(r, 0), max(c, 0)
    y = x[r0:max(r + shape[0], 0), c0:max(c + shape[1], 0)]
    out[r0 - r:r0 - r + y.shape[0], c0 - c:c0 - c + y.shape[1]] = y
    return out
