"""Shared code of the tiled ViT encoders (features/vit_tile.py): the superpixel grid, the shifted tilings, the
accumulation of patch and CLS tokens per superpixel, and the mean RGB of each superpixel (HIPT's computation).
Moved unchanged from extract_features_tile.py (2026-11-20, md5 bf751c74); the tile geometry now comes from the
encoder registry (features/registry.py)."""
import hashlib
import time

import numpy as np
from einops import reduce
from PIL import Image

from features.registry import SUPERPIXEL_PX as SP

Image.MAX_IMAGE_PIXELS = None


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def mean_rgb(img):
    """(3, H/16, W/16) float32, exactly as HIPT (features/hipt_extract.py, embs['rgb'])"""
    return np.stack([reduce(img[..., i].astype(np.float16) / 255.0, '(h1 h) (w1 w) -> h1 w1', 'mean', h=SP, w=SP)
                     .astype(np.float32) for i in range(3)])


def tiles(n_rows, n_cols, tile_sp, offsets):
    """(offset, top-left superpixel row, col) of every tile of the shifted tilings covering the grid"""
    for oy in offsets:
        for ox in offsets:
            for r in range(-oy, n_rows, tile_sp):
                for c in range(-ox, n_cols, tile_sp):
                    yield (oy, ox), r, c


def prepare(padded, pad_px, r, c, tile_sp, transform):
    """the tile's pixels (tile_sp x 16 px square) -> the model's transform -> (3, S, S) float32"""
    y0, x0 = pad_px + r * SP, pad_px + c * SP
    return transform(Image.fromarray(padded[y0:y0 + tile_sp * SP, x0:x0 + tile_sp * SP])).numpy()


def extract(img, entry, encode, transform, batch_size=32, log=print, name=''):
    """img (H, W, 3) uint8; entry: registry entry (tile_sp, input_px, offsets); encode(batch (B, 3, S, S) float32
    ndarray) -> (cls (B, D), tokens (B, g, g, D)) ndarrays. Returns token mean, CLS mean (H/16, W/16, D) float32 and the
    contribution count per superpixel (checked: every superpixel gets one contribution per tiling)."""
    T, S, offsets = entry['tile_sp'], entry['input_px'], entry['offsets']
    H, W = img.shape[0] // SP, img.shape[1] // SP
    assert img.shape[0] == H * SP and img.shape[1] == W * SP, 'image size must be a multiple of 16 px'
    pad_px = T * SP
    padded = np.pad(img, ((pad_px, pad_px), (pad_px, pad_px), (0, 0)), mode='edge')
    tok = cls = None
    cnt = np.zeros((H, W), np.int32)
    todo = list(tiles(H, W, T, offsets))
    log(f'{name}: {len(todo)} tiles ({T} x {T} superpixels, input {S} px), {len(offsets) ** 2} tilings')
    t0 = time.time()
    for b in range(0, len(todo), batch_size):
        part = todo[b:b + batch_size]
        x = np.stack([prepare(padded, pad_px, r, c, T, transform) for _, r, c in part])
        assert x.shape[1:] == (3, S, S), x.shape
        c_out, t_out = encode(x)
        assert t_out.shape[1:3] == (T, T), (t_out.shape, T)
        if tok is None:
            tok = np.zeros((H, W, t_out.shape[-1]), np.float64)
            cls = np.zeros((H, W, c_out.shape[-1]), np.float64)
        for i, (_, r, c) in enumerate(part):
            r0, r1, c0, c1 = max(r, 0), min(r + T, H), max(c, 0), min(c + T, W)
            tok[r0:r1, c0:c1] += t_out[i, r0 - r:r1 - r, c0 - c:c1 - c]
            cls[r0:r1, c0:c1] += c_out[i]
            cnt[r0:r1, c0:c1] += 1
        if (b // batch_size) % 200 == 0:
            log(f'  {b + len(part)}/{len(todo)} tiles, {time.time() - t0:.0f} s')
    n = len(offsets) ** 2
    assert (cnt == n).all(), f'contributions per superpixel: {np.unique(cnt)} (expected {n})'
    return (tok / n).astype(np.float32), (cls / n).astype(np.float32), cnt
