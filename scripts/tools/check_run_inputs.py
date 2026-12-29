"""Read-only check of the raw inputs of a Pixel2Gene run (run_pixel2gene.sh stage 1).

  python tools/check_run_inputs.py <INPUT_PREF> [--um_per_px 0.5]

Inputs under the prefix: cnts.parquet (or cnts.tsv), locs.tsv / locs.parquet (columns x, y in pixels of the image;
or locs-raw.* in raw pixels), radius.txt (or radius-raw.txt), and he.jpg at 0.5 um/px or he-raw.jpg with
pixel-size-raw.txt (um/px of the raw image). Checks (exit 1 on any failure):
  - cnts and locs have the same row index (training pairs them by row)
  - the pipeline works at 0.5 um/px (16-px superpixel = 8 um): he.jpg must be at that resolution (--um_per_px, and
    pixel-size.txt if present); with he-raw.jpg, pixel-size-raw.txt must be a positive number
  - every spot lies inside the image (locs against he.jpg, or locs-raw against he-raw.jpg; locs against he-raw.jpg
    rescaled when only he-raw.jpg is given)
  - the radius is a positive number
Prints a summary: spots, genes, image size, um/px, superpixel grid, single-spot superpixels.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
TARGET_UM_PER_PX = 0.5
FACTOR = 16


def number(path):
    try:
        v = float(open(path).read().split()[0])
    except (OSError, ValueError, IndexError):
        sys.exit(f'FAIL: {path} does not hold a number')
    if not v > 0:
        sys.exit(f'FAIL: {path}: {v} is not positive')
    return v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('pref')
    ap.add_argument('--um_per_px', type=float, default=TARGET_UM_PER_PX)
    a = ap.parse_args()
    p = a.pref
    fails = []
    ex = lambda f: os.path.isfile(p + f)
    # cnts / locs
    if ex('cnts.parquet'):
        cidx = pd.read_parquet(p + 'cnts.parquet', columns=[]).index
        import pyarrow.parquet as pq
        n_genes = len([c for c in pq.read_schema(p + 'cnts.parquet').names if not c.startswith('__')])
    elif ex('cnts.tsv'):
        c = pd.read_csv(p + 'cnts.tsv', sep='\t', index_col=0, nrows=None)
        cidx, n_genes = c.index, c.shape[1]
    else:
        sys.exit(f'FAIL: no {p}cnts.parquet / cnts.tsv')
    raw_locs = False
    for f in ('locs.parquet', 'locs.tsv', 'locs-raw.parquet', 'locs-raw.tsv'):
        if ex(f):
            locs = pd.read_parquet(p + f) if f.endswith('.parquet') else pd.read_csv(p + f, sep='\t', index_col=0)
            raw_locs = f.startswith('locs-raw')
            break
    else:
        sys.exit(f'FAIL: no {p}locs.tsv / locs.parquet')
    if not {'x', 'y'} <= set(locs.columns):
        fails.append(f'locs: columns x and y are required, found {list(locs.columns)}')
    if not isinstance(cidx, pd.RangeIndex) and (len(cidx) != len(locs) or not (cidx == locs.index).all()):
        fails.append(f'cnts and locs rows differ ({len(cidx)} vs {len(locs)} rows, or a different index order)')
    # image and resolution
    if ex('he.jpg'):
        img, img_um = 'he.jpg', a.um_per_px
        if abs(a.um_per_px - TARGET_UM_PER_PX) > 1e-9:
            fails.append(f'he.jpg must be at {TARGET_UM_PER_PX} um/px (16-px superpixels = 8 um); for another resolution '
                         f'give he-raw.jpg and pixel-size-raw.txt instead (got --um_per_px {a.um_per_px})')
        if ex('pixel-size.txt') and abs(number(p + 'pixel-size.txt') - TARGET_UM_PER_PX) > 1e-9:
            fails.append(f'pixel-size.txt is {number(p + "pixel-size.txt")}, expected {TARGET_UM_PER_PX}')
    elif ex('he-raw.jpg'):
        img = 'he-raw.jpg'
        if not ex('pixel-size-raw.txt'):
            sys.exit('FAIL: he-raw.jpg needs pixel-size-raw.txt (um per pixel of the raw image)')
        img_um = number(p + 'pixel-size-raw.txt')
    else:
        sys.exit(f'FAIL: no {p}he.jpg or he-raw.jpg')
    W, H = Image.open(p + img).size
    scale = img_um / TARGET_UM_PER_PX                      # raw px -> 0.5 um/px
    if img == 'he-raw.jpg' and not raw_locs:              # locs already at 0.5 um/px, image will be rescaled
        Wt, Ht = W * scale, H * scale
    else:
        Wt, Ht = W, H
    x, y = locs['x'].to_numpy(float), locs['y'].to_numpy(float)
    out = int(((x < 0) | (y < 0) | (x >= Wt) | (y >= Ht)).sum())
    if out:
        fails.append(f'{out} spots lie outside the image ({img} {W} x {H} px'
                     f'{f", {Wt:.0f} x {Ht:.0f} after rescaling" if (Wt, Ht) != (W, H) else ""})')
    # radius
    rad_f = 'radius.txt' if ex('radius.txt') else 'radius-raw.txt' if ex('radius-raw.txt') else None
    if rad_f is None:
        fails.append('no radius.txt / radius-raw.txt')
        rad = float('nan')
    else:
        rad = number(p + rad_f)
    # superpixels (training rule: locs // 16, superpixels with exactly one spot)
    xs, ys = (x, y) if not (img == 'he-raw.jpg' and raw_locs) else (x * scale, y * scale)
    sp = np.stack([ys // FACTOR, xs // FACTOR], 1).round().astype(int)
    _, cnt = np.unique(sp, axis=0, return_counts=True)
    print(f'inputs {p}: {len(locs)} spots, {n_genes} genes; {img} {W} x {H} px at {img_um} um/px '
          f'(at 0.5 um/px: {Wt:.0f} x {Ht:.0f} px, superpixel grid {int(np.ceil(Ht / FACTOR))} x {int(np.ceil(Wt / FACTOR))}); '
          f'{rad_f} {rad}; superpixels with exactly one spot {(cnt == 1).sum()}, with two or more {(cnt > 1).sum()} '
          f'({int(cnt[cnt > 1].sum())} spots, dropped in training)')
    if fails:
        for f in fails:
            print('FAIL:', f)
        sys.exit(1)
    print('inputs OK')


if __name__ == '__main__':
    main()
