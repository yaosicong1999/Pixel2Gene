"""Shared by the Fig. 4 scripts: revision 1's panels (r1_panels/), colours and cluster matching.

r1_panels/ was extracted at native size from figure4.pdf (one pixel per superpixel). The gastric cluster panels are stretched
vertically in the published figure (observed 6.7 %, enhanced 5.4 %, TLS 7.3 % taller than the gene maps); they were
put back on the superpixel grid. Colours went through CMYK, hence the tables below.
"""
import os
import pickle
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.dirname(HERE), os.path.join(REPO, 'baselines'), os.path.join(REPO, 'core')]
K = 18
_t = plt.get_cmap('tab20')
RGB = np.array([_t((i // 10) + (i % 10) * 2)[:3] for i in range(20)])         # cmap_tab20 of core/visual.py
R1_RGB = {'Gastric': [(57, 116, 187), (244, 109, 22), (55, 165, 62), (216, 35, 38), (143, 85, 176), (135, 73, 67), (219, 92, 181),
                      (120, 122, 123), (177, 192, 27), (78, 196, 207), (179, 200, 235), (249, 177, 98), (151, 215, 117),
                      (246, 128, 144), (199, 168, 218), (193, 147, 141), (248, 164, 213), (199, 198, 196)],
          'HBC': [(39, 141, 206), (241, 134, 37), (39, 173, 71), (209, 56, 67), (152, 115, 192), (147, 99, 93), (226, 120, 194),
                  (132, 139, 145), (188, 192, 46), (32, 182, 227), (174, 204, 236), (244, 185, 126), (151, 217, 148),
                  (244, 151, 158), (197, 180, 217), (196, 161, 160), (239, 181, 211), (199, 202, 209)]}
TURBO = (matplotlib.colormaps['turbo'](np.arange(256))[:, :3] * 255).astype(np.uint8)
MIN_SHARE = 0.10
SHADES = [0.5, -0.4, 0.75, -0.6]          # towards white (> 0) or black (< 0), in this order for clusters of the same reference cluster


def r1_image(name):
    return np.array(Image.open(f'{HERE}/r1_panels/{name}.png').convert('RGB'))


def r1_levels(name):
    """revision 1's gene panel -> nearest turbo level (0-255), foreground, image."""
    a = r1_image(name)
    col, inv = np.unique(a.reshape(-1, 3).astype(int), axis=0, return_inverse=True)
    lev = np.concatenate([((c[:, None] - TURBO[None].astype(int)) ** 2).sum(-1).argmin(1) for c in np.array_split(col, len(col) // 5000 + 1)])
    return lev[inv.reshape(-1)].reshape(a.shape[:2]), ~(a >= 250).all(-1), a


def r1_clusters(sample, source):
    """revision 1's cluster panel -> cluster numbers 0-17, -1 outside."""
    a = r1_image(f'{sample}_clusters_{source}').astype(int)
    lab = np.full(a.shape[:2], -1)
    for i, c in enumerate(R1_RGB[sample]):
        lab[(a == c).all(-1)] = i
    assert ((lab >= 0) | (a >= 250).all(-1)).mean() > 0.999, f'{sample} {source}: colours not recognised'
    return lab


def render(x, background=None):
    """map scaled to 0-1, NaN outside -> uint8 RGB; outside white or the background (plot_super of shared/my_utils.py)."""
    img = (matplotlib.colormaps['turbo'](x)[..., :3] * 255).astype(np.uint8)
    img[~np.isfinite(x)] = 255 if background is None else background[~np.isfinite(x)]
    return img


def load_map(pred, gene, mask):
    x = np.asarray(pickle.load(open(f'{pred}cnts-super/{gene}.pickle', 'rb'))).astype(np.float32)
    assert x.shape == mask.shape, f'{gene}: map {x.shape}, mask {mask.shape}'
    return np.where(mask, x, np.nan)


def crosstab(x, y, k=K):
    v = (x >= 0) & (y >= 0)
    return np.bincount(x[v] * k + y[v], minlength=k * k).reshape(k, k)


def align(ref, lab, k=K):
    """lab renumbered to ref's cluster numbers: one to one, most shared superpixels (plot_cluster_aligned.py)."""
    from scipy.optimize import linear_sum_assignment
    r, c = linear_sum_assignment(-crosstab(ref, lab, k))
    new = np.full(k, -1)
    new[c] = r
    return np.where(lab >= 0, new[lab], -1)


def mapped_colours(ref, lab, k=K):
    """Colours by location, as in Fig. 2c: a cluster with less than MIN_SHARE of its superpixels in the reference cluster of
    the same number gets a shade of the reference cluster that holds most of it. Returns the colours and the table."""
    import pandas as pd
    m = crosstab(ref, lab, k)
    share = m / np.maximum(m.sum(0), 1)
    rgb, used, rows = RGB[:k].copy(), {}, []
    for j in np.argsort(-m.sum(0), kind='stable'):
        top = int(share[:, j].argmax())
        own = bool(share[j, j] >= MIN_SHARE)
        if not own:
            s = SHADES[used.get(top, 0) % len(SHADES)]
            used[top] = used.get(top, 0) + 1
            rgb[j] = RGB[top] + (1 - RGB[top]) * s if s > 0 else RGB[top] * (1 + s)
        rows.append({'cluster': j + 1, 'superpixels': int(m[:, j].sum()), 'share_in_same_number': share[j, j],
                     'main_observed_cluster': top + 1, 'share_in_main_observed': share[top, j],
                     'colour': f'observed {j + 1}' if own else f'shade of observed {top + 1}'})
    return rgb, pd.DataFrame(rows).sort_values('cluster')


def colour(lab, rgb=RGB):
    img = np.full(lab.shape + (3,), 255, np.uint8)
    img[lab >= 0] = (rgb[lab[lab >= 0]] * 255).astype(np.uint8)
    return img
