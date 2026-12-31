"""Shared I/O and helpers of the baselines (spatial.py, histology_knn.py). Copied from
benchmarks/crcp2d_downsampling/baselines/common.py (tag r2-crcp2d-benchmark); the computation is unchanged, only the output folder
handling differs (SettingWriter).

Output, one folder per method setting (SettingWriter): <folder>/cnts-super/<gene>.pickle, (H, W) float16, NaN
outside the domain (the per-gene format of Pixel2Gene's combined predictions), <folder>/predict-gene-names.txt and
<folder>/params.txt. The folder is written as <folder>.partial/ and renamed when the setting is complete, so a
folder that exists is complete.

Bins (load_bins): rows of locs.tsv|parquet (whose index must equal the row index stored in cnts.parquet, if any;
checked) mapped to 16-px superpixels (y // 16, x // 16), superpixels hit by more than one bin dropped (as plot_comparison_downsampled_xenium.handle_locations and
utils.remove_duplicate_locs), then only bins inside the mask. Bins are ordered row-major by superpixel
(the handle_locations order); that order is the bin index used to break distance ties.

Neighbour averaging (prefix_means): neighbours sorted by (distance, bin index); the mean over the first k is
read from one cumulative sum over the sorted neighbours. Counts are integers, so the float32 cumulative sums
are exact and the result does not depend on chunking or summation order.
"""
import datetime
import hashlib
import json
import os
import pickle
import socket
import subprocess
import sys

import numpy as np
import pandas as pd
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
FACTOR = 16


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for c in iter(lambda: f.read(1 << 24), b''):
            h.update(c)
    return h.hexdigest()


def read_lines(path):
    return [l.strip() for l in open(path) if l.strip()]


def load_mask(path):
    """As utils.load_mask: any channel > 0."""
    a = np.array(Image.open(path)).astype(np.uint8)
    if a.ndim == 3 and a.shape[-1] == 4:
        a = a[..., :3]
    a = a > 0
    return a.any(2) if a.ndim == 3 else a


def load_locs(pref):
    if os.path.exists(pref + 'locs.parquet'):
        return pd.read_parquet(pref + 'locs.parquet')
    return pd.read_csv(pref + 'locs.tsv', sep='\t', index_col=0)


def check_rows_aligned(pref, locs_index):
    """cnts.parquet rows are read by position: if the parquet stores a row index, it must equal the locs index."""
    idx = pd.read_parquet(pref + 'cnts.parquet', columns=[]).index
    if isinstance(idx, pd.RangeIndex):
        assert len(idx) == len(locs_index), f'{pref}: cnts.parquet has {len(idx)} rows, locs {len(locs_index)}'
        return
    if len(idx) != len(locs_index) or not (idx == locs_index).all():
        sys.exit(f'{pref}: the row index of cnts.parquet differs from the locs index (rows would be misaligned)')


def load_bins(pref, mask):
    """(n, 2) int superpixel (row, col) and (n,) data rows of the single-bin superpixels inside mask."""
    locs = load_locs(pref)
    check_rows_aligned(pref, locs.index)
    locs = locs.astype(float)
    g = np.stack([locs['y'], locs['x']], -1)
    g //= FACTOR
    g = g.round().astype(int)
    _, first, n = np.unique(g, axis=0, return_index=True, return_counts=True)
    rows = first[n == 1]                        # row-major superpixel order (np.unique order)
    sp = g[rows]
    assert (sp >= 0).all() and (sp[:, 0] < mask.shape[0]).all() and (sp[:, 1] < mask.shape[1]).all(), \
        'bins fall outside the mask grid'
    keep = mask[sp[:, 0], sp[:, 1]]
    return sp[keep], rows[keep]


def load_counts(pref, genes, rows, chunk=500):
    """(len(rows), len(genes)) float32 counts, columns in gene order."""
    import pyarrow.parquet as pq
    have = set(pq.read_schema(pref + 'cnts.parquet').names)
    miss = [g for g in genes if g not in have]
    if miss:
        sys.exit(f'{pref}cnts.parquet: {len(miss)} genes missing, e.g. {miss[:5]}')
    blocks = []
    for s in range(0, len(genes), chunk):
        blocks.append(pd.read_parquet(pref + 'cnts.parquet', columns=genes[s:s + chunk]).to_numpy(np.float32)[rows])
    x = np.concatenate(blocks, 1) if blocks else np.zeros((len(rows), 0), np.float32)
    return x


def code_info(files):
    """md5 of each code file and the git commit (+ dirty flag) of the folder of the first file."""
    d = os.path.dirname(os.path.abspath(files[0]))
    try:
        commit = subprocess.run(['git', '-C', d, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(['git', '-C', d, 'status', '--porcelain', '--'] + [os.path.basename(f) for f in files],
                               capture_output=True, text=True).stdout.strip()
    except OSError:
        commit, dirty = None, None
    return {'files': {os.path.basename(f): md5(f) for f in files}, 'git_commit': commit,
            'uncommitted_changes_in_these_files': bool(dirty) if dirty is not None else None}


def env_info():
    return {'host': socket.gethostname(), 'conda_env': os.environ.get('CONDA_DEFAULT_ENV'),
            'python': sys.version.split()[0], 'numpy': np.__version__, 'lsf_job': os.environ.get('LSB_JOBID')}


class SettingWriter:
    """One output folder (see the module docstring): written as <folder>.partial/, renamed to <folder>/ by finish()."""

    def __init__(self, folder, method, params, inputs, code, domain):
        self.final = folder.rstrip('/')
        self.dir = self.final + '.partial/'
        self.sup = self.dir + 'cnts-super/'
        os.makedirs(self.sup, exist_ok=True)
        self.domain = domain
        self.meta = {'method': method, 'params': params, 'inputs': inputs}
        self.code = code
        self.added = []

    def missing(self, genes):
        return [g for g in genes if not os.path.exists(f'{self.sup}{g}.pickle')]

    def save(self, gene, values):
        """values: (n_domain,) in row-major domain order, or an (H, W) image (NaN outside the domain)."""
        if values.ndim == 1:
            img = np.full(self.domain.shape, np.nan, np.float32)
            img[self.domain] = values
        else:
            img = values
        tmp = f'{self.sup}.{gene}.pickle.tmp'
        with open(tmp, 'wb') as f:
            pickle.dump(img.astype(np.float16), f)
        os.replace(tmp, f'{self.sup}{gene}.pickle')
        self.added.append(gene)

    def finish(self, extra=None, genes=None):
        present = sorted(f[:-7] for f in os.listdir(self.sup) if f.endswith('.pickle') and not f.startswith('.'))
        order = [g for g in (genes or present) if g in set(present)]
        with open(self.dir + 'predict-gene-names.txt', 'w') as f:
            f.write('\n'.join(order) + '\n')
        run = {'date': datetime.datetime.now().isoformat(timespec='seconds'), 'n_genes': len(present),
               'code': self.code, 'env': env_info()}
        if extra:
            run.update(extra)
        with open(self.dir + 'params.txt', 'w') as f:
            for key in ('method', 'params', 'inputs'):
                f.write(f'{key}: {json.dumps(self.meta[key])}\n')
            for key, v in run.items():
                f.write(f'{key}: {json.dumps(v)}\n')
        os.rename(self.dir.rstrip('/'), self.final)


def prefix_means(nbr, values, ks, device, q_chunk=2048, g_chunk=None, out=None, weight=1.0):
    """Means over the first k neighbours, for every k in ks.

    nbr     (n_query, max(ks)) int64 numpy, neighbour (row of values) indices sorted by (distance, index)
    values  (n_ref, n_genes) float32 numpy, integer counts (exact float32 sums)
    out     None, or {k: (n_query, n_genes) float64 numpy} to which weight * mean is added
    returns {k: (n_query, n_genes) float64 numpy}
    """
    import torch
    assert np.all(values == np.round(values)), 'prefix_means expects integer counts (exact float32 sums)'
    assert values.size == 0 or values.max() * nbr.shape[1] < 2 ** 24, 'float32 sums would not be exact'
    ks = sorted(ks)
    assert ks[-1] <= nbr.shape[1]
    n_q, n_g = nbr.shape[0], values.shape[1]
    if out is None:
        out = {k: np.zeros((n_q, n_g), np.float64) for k in ks}
    if g_chunk is None:
        g_chunk = max(1, int(2.5e9 // (4 * q_chunk * ks[-1])))
    kidx = torch.tensor([k - 1 for k in ks], device=device)
    for g0 in range(0, n_g, g_chunk):
        v = torch.from_numpy(np.ascontiguousarray(values[:, g0:g0 + g_chunk])).to(device)
        for q0 in range(0, n_q, q_chunk):
            idx = torch.from_numpy(nbr[q0:q0 + q_chunk, :ks[-1]]).to(device)
            c = torch.cumsum(v[idx], dim=1)                    # (q, kmax, g) exact integer sums
            sel = c.index_select(1, kidx).double().cpu().numpy()  # (q, len(ks), g)
            for j, k in enumerate(ks):
                out[k][q0:q0 + q_chunk, g0:g0 + g_chunk] += weight * (sel[:, j, :] / k)
    return out
