"""Evaluation baselines that use only the observed (downsampled) counts and their positions.

  gaussian     normalised convolution on the superpixel grid: y = G_s * (x . m) / G_s * m, m = superpixels
               that carry an observed bin inside the mask; scipy gaussian_filter, mode 'constant', kernel
               truncated at 4 sigma; sigma in superpixels (1 superpixel = 16 px = 8 um). Same computation as
               exploratory/superseded/revision2_benchmark_downsampled_gaussian.py (float32 image, ratio in float32).
  spatial_knn  mean of the k nearest observed bins inside the mask (self included); distance = Euclidean on
               the superpixel grid (integer squared distance), ties broken by bin index (row-major superpixel
               order), so the neighbour sets are unique. One neighbour table at max(k); every k is a prefix.
  constant     each gene's mean observed count over the observed bins inside the mask, at every mask superpixel.

Domain: every superpixel of --mask gets a value (NaN elsewhere). Observed bins: single-bin superpixels inside
--mask (baselines_common.load_bins). With the standard tissue mask (locs n HistoSweep) every mask superpixel
carries exactly one bin.

Copied from benchmarks/crcp2d_downsampling/baselines/spatial.py (tag r2-crcp2d-benchmark); the computation is unchanged, only the
output folders and the default device differ.
Output: <out_root>/run_gaussian_<8 x sigma>um/, <out_root>/run_spatialknn_k<k>/, <out_root>/run_constant/ (common.py).

usage (baselines/run_baselines.sh):
  python paper/baselines/spatial.py --pref <INPUT> --mask <PREP>mask-small-locs.png --genes <PREP>gene-names.txt \\
      --out_root <OUT_ROOT> --gaussian 1 2 4 --knn 9 25 49 --constant
"""
import argparse
import os
import time

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

import common as bc  # baselines/common.py (this folder)


def knn_table(locs, query, kmax, margin=64):
    """(n_query, kmax) int64 neighbour indices into locs, sorted by (integer squared distance, index)."""
    n = len(locs)
    assert kmax <= n
    tree = cKDTree(locs.astype(np.float64))
    out = np.empty((len(query), kmax), np.int64)
    todo = np.arange(len(query))
    kq = min(n, kmax + margin)
    while len(todo):
        redo = []
        for s in range(0, len(todo), 20000):
            qi = todo[s:s + 20000]
            _, idx = tree.query(query[qi].astype(np.float64), k=kq, workers=-1)
            idx = idx.reshape(len(qi), kq)
            d2 = ((locs[idx] - query[qi][:, None, :]) ** 2).sum(-1).astype(np.int64)
            key = np.sort(d2 * n + idx, axis=1)            # (d2, index) order
            d2s = key // n
            # complete iff some retrieved bin is strictly farther than the kmax-th (all ties retrieved)
            ok = (d2s[:, kmax - 1] < d2s[:, -1]) | (kq == n)
            out[qi[ok]] = key[ok, :kmax] % n
            redo.append(qi[~ok])
        todo = np.concatenate(redo)
        if len(todo):
            print(f'  {len(todo)} queries with ties beyond {kq} neighbours: re-query with k={min(n, 2 * kq)}')
            kq = min(n, 2 * kq)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pref', required=True, help='observed (downsampled) data prefix: cnts.parquet, locs.tsv')
    ap.add_argument('--mask', required=True, help='domain mask on the superpixel grid')
    ap.add_argument('--genes', required=True, help='gene list file')
    ap.add_argument('--out_root', required=True, help='folder of the run_<method>_<setting>/ output folders')
    ap.add_argument('--gaussian', type=float, nargs='*', default=[], help='sigmas (superpixels)')
    ap.add_argument('--knn', type=int, nargs='*', default=[], help='k values (self included)')
    ap.add_argument('--constant', action='store_true')
    ap.add_argument('--device', default='cpu', help='torch device for the kNN averaging (cpu|cuda)')
    ap.add_argument('--chunk', type=int, default=100, help='genes per block')
    a = ap.parse_args()
    out = a.out_root.rstrip('/') + '/'
    genes = bc.read_lines(a.genes)
    domain = bc.load_mask(a.mask)
    locs, rows = bc.load_bins(a.pref, domain)
    print(f'mask {a.mask}: {domain.sum()} superpixels; {len(locs)} observed single-bin superpixels inside')
    inputs = {'pref': os.path.abspath(a.pref), 'cnts_md5': bc.md5(a.pref + 'cnts.parquet'),
              'locs_md5': bc.md5(a.pref + ('locs.parquet' if os.path.exists(a.pref + 'locs.parquet') else 'locs.tsv')),
              'mask': os.path.abspath(a.mask), 'mask_md5': bc.md5(a.mask),
              'n_domain': int(domain.sum()), 'n_observed_bins': int(len(locs))}
    code = bc.code_info([os.path.abspath(__file__), bc.__file__])

    writers = {}
    for s in a.gaussian:
        writers[('gaussian', s)] = bc.SettingWriter(f'{out}run_gaussian_{8 * s:g}um', 'gaussian_normalised_convolution',
                                                    {'sigma_superpixels': s, 'truncate_sigmas': 4.0, 'mode': 'constant'},
                                                    inputs, code, domain)
    for k in a.knn:
        writers[('knn', k)] = bc.SettingWriter(f'{out}run_spatialknn_k{k}', 'spatial_knn_mean',
                                               {'k_including_self': k, 'distance': 'euclidean superpixel grid',
                                                'ties': 'bin index (row-major superpixel order)'}, inputs, code, domain)
    if a.constant:
        writers[('constant', 0)] = bc.SettingWriter(f'{out}run_constant', 'constant_mask_mean',
                                                    {'value': 'mean observed count over the observed bins in the mask'},
                                                    inputs, code, domain)
    todo = {key: set(w.missing(genes)) for key, w in writers.items()}
    need = [g for g in genes if any(g in t for t in todo.values())]
    print({f'{m}{p:g}': len(t) for (m, p), t in todo.items()}, '-> genes to read:', len(need))

    support = np.zeros(domain.shape, np.float32)
    support[locs[:, 0], locs[:, 1]] = 1
    weight = {s: gaussian_filter(support, s, mode='constant') for s in a.gaussian}
    valid = {s: domain & (weight[s] > 0) for s in a.gaussian}
    for s in a.gaussian:
        print(f'sigma {s:g}: {valid[s].sum()} of {domain.sum()} domain superpixels within reach of a bin')

    ks = sorted(k for k in a.knn if todo[('knn', k)])
    nbr = None
    if ks:
        t = time.time()
        query = np.argwhere(domain)
        nbr = knn_table(locs, query, max(ks))
        d = np.sqrt(((locs[nbr[:, -1]] - query) ** 2).sum(-1))
        print(f'kNN table {nbr.shape} in {time.time() - t:.0f} s; distance of the {max(ks)}-th neighbour: '
              f'median {np.median(d):.2f}, max {d.max():.2f} superpixels')

    for g0 in range(0, len(need), a.chunk):
        chunk = need[g0:g0 + a.chunk]
        vals = bc.load_counts(a.pref, chunk, rows)
        print(f'genes {g0}-{g0 + len(chunk) - 1} of {len(need)}', flush=True)
        for j, g in enumerate(chunk):
            img = np.zeros(domain.shape, np.float32)
            img[locs[:, 0], locs[:, 1]] = vals[:, j]
            for s in a.gaussian:
                if g in todo[('gaussian', s)]:
                    sm = gaussian_filter(img, s, mode='constant')
                    o = np.full(domain.shape, np.nan, np.float32)
                    o[valid[s]] = sm[valid[s]] / weight[s][valid[s]]
                    writers[('gaussian', s)].save(g, o)
            if a.constant and g in todo[('constant', 0)]:
                writers[('constant', 0)].save(g, np.full(int(domain.sum()), vals[:, j].astype(np.float64).mean()))
        if ks:
            res = bc.prefix_means(nbr, vals, ks, a.device)
            for k in ks:
                for j, g in enumerate(chunk):
                    if g in todo[('knn', k)]:
                        writers[('knn', k)].save(g, res[k][:, j])
    for key, w in writers.items():
        extra = {}
        if key[0] == 'gaussian':
            extra['n_domain_with_value'] = int(valid[key[1]].sum())
        w.finish(extra, genes)
    print('DONE')


if __name__ == '__main__':
    main()
