"""Evaluation baseline: histology kNN. Each mask superpixel takes the mean downsampled count of the k reference
bins whose histology feature vectors are nearest to its own. No folds.

The neighbour search and averaging are those of benchmarks/crcp2d_downsampling/baselines/histology_knn.py (tag r2-crcp2d-benchmark);
the references differ: every observed bin of --mask instead of each fold's training bins (no fold averaging).

Feature vector: Pixel2Gene's input, i.e. concat(cls 192, sub 384, rgb 3) of embeddings-hipt.pickle (raw HIPT; the
former embeddings-hipt-raw.pickle, byte-identical) at the
bin's own superpixel (impute_by_basic.get_embeddings, emb_type hipt_raw; radius 8 px = 1 superpixel).
  --features raw     the vector as is (unscaled)
  --features zscore  each dimension z-scored with the mean and SD (ddof 0) of the references,
                     applied to the references and to every query (a dimension with SD 0 is left unscaled)
References = every single-bin superpixel inside --mask, with its downsampled count; queries = every superpixel of
--mask; Euclidean distance; uniform mean of the k nearest references, the query itself included (a query that is
a reference finds itself at distance 0), as in spatial kNN.

Exact, chunk-independent neighbours: candidates = the max(k) + margin nearest by a float64 GEMM distance
(|q|^2 + |r|^2 - 2 q.r) on the GPU; exact squared distances of the candidates are then recomputed elementwise
(differences, squares, a fixed pairwise tree of additions over the 579 dimensions zero-padded to 640), so a
pair's distance depends only on the two vectors; candidates sorted by (exact distance, reference index). A
query is accepted only if its max(k)-th exact distance is below the largest candidate GEMM distance minus a
tolerance (1e-9 x (|q|^2 + max |r|^2), far above the GEMM rounding error), which guarantees no non-candidate
is nearer or tied; otherwise it is re-searched with twice the candidates.

Output: <out_root>/run_histknn_k<k>/ (common.py), each with feature_scale.tsv (per block: range of per-dimension
means and SDs over the mask superpixels, total variance and its share = the block's weight in the Euclidean distance).

usage (baselines/run_baselines.sh):
  python paper/baselines/histology_knn.py --prep <PREP> --features zscore --mask <PREP>mask-small-locs.png \\
      --genes <PREP>gene-names.txt --out_root <OUT_ROOT> --k 10 50 100
"""
import argparse
import os
import pickle
import time

import numpy as np
import pandas as pd
import torch

import common as bc  # baselines/common.py (this folder)

BLOCKS = [('cls', 0, 192), ('sub', 192, 576), ('rgb', 576, 579)]


def features_file(arm_dir):
    f = arm_dir + 'embeddings-hipt.pickle'
    return f if os.path.exists(f) else arm_dir + 'embeddings-hipt-raw.pickle'


def load_features(arm_dir):
    e = pickle.load(open(features_file(arm_dir), 'rb'))
    x = np.concatenate([np.asarray(e[k]) for k in ('cls', 'sub', 'rgb')], axis=0)   # (579, H, W) as get_embeddings
    return x.transpose(1, 2, 0)


def padded_width(d):
    """Smallest 5 * 2^m >= d: the width the fixed addition tree of tree_sq_dist reduces to 5 terms (579 -> 640)."""
    w = 5
    while w < d:
        w *= 2
    return w


def tree_sq_dist(q, r):
    """Exact squared distances, elementwise: q (n, 1, W), r (n, K, W) float64, W = padded_width(dims) -> (n, K)."""
    e = q - r
    e = e * e
    w = e.shape[-1]
    while w > 5:
        w //= 2
        e = e[..., :w] + e[..., w:2 * w]
    return (((e[..., 0] + e[..., 1]) + e[..., 2]) + e[..., 3]) + e[..., 4]


def exact_knn(fq, fr, kmax, device, margin=64, q_chunk=256):
    """(n_q, kmax) int64 indices into fr, sorted by (exact squared distance, index); see the module docstring."""
    n_q, n_r = len(fq), len(fr)
    assert kmax <= n_r
    W = padded_width(fq.shape[1])
    pad = lambda a: torch.cat([torch.from_numpy(a), torch.zeros(len(a), W - a.shape[1], dtype=torch.float64)], 1).to(device)
    Q, R = pad(fq), pad(fr)
    qn, rn = (Q * Q).sum(1), (R * R).sum(1)
    rmax = rn.max()
    out = np.empty((n_q, kmax), np.int64)
    todo = np.arange(n_q)
    K = min(n_r, kmax + margin)
    n_retry = 0
    while len(todo):
        redo = []
        for s in range(0, len(todo), q_chunk):
            qi = torch.from_numpy(todo[s:s + q_chunk]).to(device)
            q = Q[qi]
            d = qn[qi, None] + rn[None, :] - 2.0 * (q @ R.T)              # GEMM distances (candidates only)
            dk, cand = torch.topk(d, K, dim=1, largest=False, sorted=False)
            cand, order = torch.sort(cand, dim=1)                         # by reference index
            dk = torch.gather(dk, 1, order)
            ex = tree_sq_dist(q[:, None, :], R[cand])
            ex_s, o2 = torch.sort(ex, dim=1, stable=True)                 # by exact distance, ties by index
            nb = torch.gather(cand, 1, o2)[:, :kmax]
            ok = ex_s[:, kmax - 1] < dk.max(1).values - 1e-9 * (qn[qi] + rmax)
            if K == n_r:
                ok[:] = True
            okc = ok.cpu().numpy()
            sel = todo[s:s + q_chunk]
            out[sel[okc]] = nb[ok].cpu().numpy()
            redo.append(sel[~okc])
        todo = np.concatenate(redo)
        if len(todo):
            n_retry += len(todo)
            print(f'    {len(todo)} queries re-searched with {min(n_r, 2 * K)} candidates', flush=True)
            K = min(n_r, 2 * K)
    return out, n_retry


def feature_scale(f, label):
    m, sd = f.mean(0), f.std(0)
    tot = (sd ** 2).sum()
    rows = []
    blocks = BLOCKS if f.shape[1] == BLOCKS[-1][2] else [('all', 0, f.shape[1])]   # HIPT layout (192 + 384 + 3) only
    for name, a, b in blocks:
        rows.append({'set': label, 'block': name, 'dims': b - a, 'mean_min': m[a:b].min(), 'mean_max': m[a:b].max(),
                     'sd_min': sd[a:b].min(), 'sd_max': sd[a:b].max(), 'sd_median': np.median(sd[a:b]),
                     'total_variance': (sd[a:b] ** 2).sum(), 'variance_share': (sd[a:b] ** 2).sum() / tot})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--prep', required=True, help='preprocessed folder (cnts.parquet, locs.tsv, embeddings, masks)')
    ap.add_argument('--features', choices=['raw', 'zscore'], required=True)
    ap.add_argument('--mask', required=True, help='domain: references (its single-bin superpixels) and queries')
    ap.add_argument('--k', type=int, nargs='+', required=True)
    ap.add_argument('--genes', required=True)
    ap.add_argument('--out_root', required=True, help='folder of the run_histknn_k<k>/ output folders')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--margin', type=int, default=64)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    arm_dir = a.prep.rstrip('/') + '/'
    out_root = a.out_root.rstrip('/') + '/'
    genes = bc.read_lines(a.genes)
    ks = sorted(set(a.k))
    domain = bc.load_mask(a.mask)
    locs_ref, rows_ref = bc.load_bins(arm_dir, domain)          # references, row-major = reference index order
    query = np.argwhere(domain)
    emb = load_features(arm_dir)
    fq = emb[query[:, 0], query[:, 1]].astype(np.float64)
    fr = emb[locs_ref[:, 0], locs_ref[:, 1]].astype(np.float64)
    del emb
    print(f'{a.mask}: {len(query)} query superpixels, {len(locs_ref)} references (single-bin); features {fq.shape}', flush=True)
    inputs = {'arm_dir': os.path.abspath(arm_dir), 'cnts_md5': bc.md5(arm_dir + 'cnts.parquet'),
              'locs_md5': bc.md5(arm_dir + ('locs.parquet' if os.path.exists(arm_dir + 'locs.parquet') else 'locs.tsv')), 'embeddings_md5': bc.md5(features_file(arm_dir)),
              'mask': os.path.abspath(a.mask), 'mask_md5': bc.md5(a.mask), 'n_query': int(len(query)), 'n_reference': int(len(locs_ref))}
    code = bc.code_info([os.path.abspath(__file__), bc.__file__])
    params = {'features': a.features, 'folds': 'none',
              'feature_vector': 'concat(cls 192, sub 384, rgb 3), raw HIPT at the bin superpixel',
              'scaling': 'none' if a.features == 'raw' else 'per-dimension z-score, mean/SD (ddof 0) over the references',
              'reference': 'every single-bin superpixel of the mask, downsampled counts (query itself included)',
              'distance': 'euclidean (exact float64, ties by reference index)', 'average': 'uniform mean'}
    writers = {k: bc.SettingWriter(f'{out_root}run_histknn_k{k}', 'histology_knn_mean', {**params, 'k': k}, inputs, code, domain) for k in ks}
    todo = {k: set(w.missing(genes)) for k, w in writers.items()}
    need = [g for g in genes if any(g in t for t in todo.values())]
    print({k: len(t) for k, t in todo.items()}, '-> genes to compute:', len(need), flush=True)

    scale = feature_scale(fq, 'mask superpixels (raw)')
    if not need:
        print('nothing to do')
        return
    counts = bc.load_counts(arm_dir, need, rows_ref)
    t0 = time.time()
    info = {'n_reference': int(len(locs_ref)), 'n_query': int(len(query))}
    if a.features == 'zscore':
        mu, sd = fr.mean(0), fr.std(0)
        zero = sd == 0
        sd = np.where(zero, 1.0, sd)
        fr, fq = (fr - mu) / sd, (fq - mu) / sd
        info['zero_sd_dims'] = int(zero.sum())
        scale += feature_scale(fr, 'references (zscore)')
    else:
        scale += feature_scale(fr, 'references (raw)')
    nbr, n_retry = exact_knn(fq, fr, ks[-1], a.device, margin=a.margin)
    del fq, fr
    t1 = time.time()
    res = bc.prefix_means(nbr, counts, ks, a.device)
    lin_r = locs_ref[:, 0] * domain.shape[1] + locs_ref[:, 1]
    lin_q = query[:, 0] * domain.shape[1] + query[:, 1]
    own = np.searchsorted(lin_r, lin_q).clip(0, len(lin_r) - 1)
    member = lin_r[own] == lin_q
    info.update({'re_searched_queries': n_retry, 'search_s': round(t1 - t0, 1), 'average_s': round(time.time() - t1, 1),
                 'queries_that_are_references': int(member.sum()),
                 'of_these_nearest_is_itself': int((member & (nbr[:, 0] == own)).sum())})
    print(info, flush=True)
    del nbr
    for w in writers.values():
        pd.DataFrame(scale).to_csv(w.dir + 'feature_scale.tsv', sep='\t', index=False, float_format='%.6g')
    for k in ks:
        for j, g in enumerate(need):
            if g in todo[k]:
                writers[k].save(g, res[k][:, j])
        writers[k].finish({'search': info}, genes)
    print('DONE')


if __name__ == '__main__':
    main()
