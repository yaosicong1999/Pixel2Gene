"""Inputs from a Pixel2Gene work folder S (demo/config.sh) and the units at each scale.

Superpixel grid: 16 px at 0.5 um/px = 8 um (Pixel2Gene's prediction grid).
Retained superpixels: superpixels of the test-fold masks S/mask-small-<mask>_test_fold_<k>.png (the QC-passed training
locations) that hold exactly one spot, as in training; each lies in exactly one test fold. Row-major order throughout.
"""
import os
import pickle
import sys

import numpy as np
import pandas as pd
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
FACTOR = 16          # pixels per superpixel side


def read_lines(path):
    return [l.strip() for l in open(path) if l.strip()]


def load_pickle(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


def load_mask(path):
    a = np.array(Image.open(path)) > 0
    if a.ndim == 3:
        a = a[..., :3].any(2)
    return a


def fold_image(S, n_folds, mask='qc'):
    """(H, W) int16 map: test fold of each retained superpixel, -1 elsewhere."""
    img = None
    for k in range(n_folds):
        m = load_mask(f'{S}mask-small-{mask}_test_fold_{k}.png')
        if img is None:
            img = np.full(m.shape, -1, np.int16)
        if (m & (img >= 0)).any():
            sys.exit(f'test folds overlap at fold {k}')
        img[m] = k
    return img


def retained(S, fold_img):
    """Retained superpixels: (n, 2) row-major coordinates, their test fold and their row in S/cnts.parquet; and the
    number of test-fold superpixels left out because they hold no spot or several."""
    coords = np.argwhere(fold_img >= 0).astype(np.int64)
    rows = count_rows(S, coords, fold_img.shape, strict=False)
    keep = rows >= 0
    coords = coords[keep]
    return coords, fold_img[coords[:, 0], coords[:, 1]].astype(np.int64), rows[keep], int((~keep).sum())


def load_oof(oof_dir, coords, fold, shape):
    """Out-of-fold predictions (core/combine_kfolds.py, or evaluation/gene_reliability.py): the (N, G) float16 array
    (memory-mapped), its genes and the row of each retained superpixel in it. The OOF superpixels may be a superset of
    the retained ones; each retained superpixel must be there, with the same test fold."""
    oof_dir = oof_dir.rstrip('/') + '/'
    z = np.load(oof_dir + 'oof_index.npz')
    sp, f = z['superpixels'].astype(np.int64), z['fold'].astype(np.int64)
    lin = sp[:, 0] * shape[1] + sp[:, 1]
    if (np.diff(lin) <= 0).any():
        sys.exit(f'{oof_dir}oof_index.npz: superpixels not in row-major order')
    want = coords[:, 0] * shape[1] + coords[:, 1]
    take = np.minimum(np.searchsorted(lin, want), len(lin) - 1)
    if not (lin[take] == want).all():
        sys.exit(f'{oof_dir}: {(lin[take] != want).sum()} retained superpixels have no out-of-fold prediction')
    if not (f[take] == fold).all():
        sys.exit(f'{oof_dir}oof_index.npz: test folds differ from the test-fold masks of this run')
    genes = read_lines(oof_dir + 'oof_genes.txt')
    oof = np.load(oof_dir + 'oof_predictions.npy', mmap_mode='r')
    if oof.shape != (len(lin), len(genes)):
        sys.exit(f'{oof_dir}oof_predictions.npy has shape {oof.shape}, expected {(len(lin), len(genes))}')
    return oof, genes, take


def load_locs(pref):
    if os.path.exists(pref + 'locs.parquet'):
        return pd.read_parquet(pref + 'locs.parquet')
    if os.path.exists(pref + 'locs.tsv'):
        return pd.read_csv(pref + 'locs.tsv', sep='\t', index_col=0)
    sys.exit(f'no {pref}locs.parquet or {pref}locs.tsv')


def count_rows(pref, coords, shape, strict=True):
    """Row of pref/cnts.parquet for each superpixel holding exactly one spot (as in training); -1 for the others, or,
    with strict, exit if there are any."""
    locs = load_locs(pref).astype(float)
    g = np.stack([locs['y'].to_numpy(), locs['x'].to_numpy()], -1) // FACTOR
    g = g.round().astype(np.int64)
    _, first, n = np.unique(g, axis=0, return_index=True, return_counts=True)
    rows = first[n == 1]
    sp = g[rows]
    inside = (sp[:, 0] >= 0) & (sp[:, 0] < shape[0]) & (sp[:, 1] >= 0) & (sp[:, 1] < shape[1])
    sp, rows = sp[inside], rows[inside]
    pos = np.full(shape, -1, np.int64)
    pos[sp[:, 0], sp[:, 1]] = rows
    r = pos[coords[:, 0], coords[:, 1]]
    if strict and (r < 0).any():
        sys.exit(f'{pref}: {(r < 0).sum()} retained superpixels hold no spot or several in these locs')
    return r


def load_counts(pref, genes, rows, chunk=500):
    """(G, n) float32 counts of genes at the given rows of pref/cnts.parquet (gene-major)."""
    import pyarrow.parquet as pq
    have = set(pq.read_schema(pref + 'cnts.parquet').names)
    miss = [g for g in genes if g not in have]
    if miss:
        sys.exit(f'{pref}cnts.parquet: {len(miss)} genes missing, e.g. {miss[:5]}')
    out = np.empty((len(genes), len(rows)), np.float32)
    for s in range(0, len(genes), chunk):
        x = pd.read_parquet(pref + 'cnts.parquet', columns=genes[s:s + chunk]).to_numpy(np.float32)
        out[s:s + chunk] = x[rows].T
    return out


def superpixel_clusters(S, coords):
    """Pixel2Gene's QC clusters (S/qc_clusters/labels_all.pickle: (H, W) int, -1 outside) at the retained superpixels."""
    lab = np.asarray(load_pickle(f'{S}qc_clusters/labels_all.pickle'))
    c = lab[coords[:, 0], coords[:, 1]].astype(np.int64)
    if (c < 0).any():
        sys.exit(f'{(c < 0).sum()} retained superpixels have no QC cluster')
    return c


def build_units(coords, fold, shape, scale, sp_cluster=None, cluster_image=None, first_half=(0, 1, 2, 3, 4)):
    """Units at one scale: scale x scale blocks of superpixels aligned at (0, 0) holding >= 1 retained superpixel.

    Cluster of a unit: from cluster_image ((H // scale, W // scale), e.g. UTOPIA's he_clusters_image_scale_<s>_num_<n>.npy)
    if given, else the most frequent superpixel cluster among its retained members (ties: smallest label).
    Half: 0 (A) if most members are in first_half folds, else 1 (B); ties go to A.
    """
    H, W = shape
    Ws = W // scale + (W % scale > 0)
    bid = (coords[:, 0] // scale) * Ws + coords[:, 1] // scale
    ub, inv = np.unique(bid, return_inverse=True)
    n = len(ub)
    members = np.bincount(inv, minlength=n)
    row, col = ub // Ws, ub % Ws
    inA = np.isin(fold, first_half).astype(float)
    shareA = np.bincount(inv, weights=inA, minlength=n) / members
    half = (shareA < 0.5).astype(np.int8)
    mixed = int(((shareA > 0) & (shareA < 1)).sum())
    if cluster_image is not None:
        cl = np.asarray(cluster_image)[row, col].astype(np.int64)
    else:
        K = int(sp_cluster.max()) + 1
        tab = np.zeros((n, K), np.int64)
        np.add.at(tab, (inv, sp_cluster), 1)
        cl = tab.argmax(1).astype(np.int64)
    if (cl < 0).any():
        sys.exit(f'scale {scale}: {(cl < 0).sum()} units without a cluster')
    return {'scale': scale, 'row': row, 'col': col, 'members': members, 'inv': inv, 'half': half, 'cluster': cl,
            'sizes': np.bincount(cl), 'mixed_units': mixed, 'grid': (H // scale + (H % scale > 0), Ws)}
