"""Fig. 2c-style clustering agreement (NMI) and cluster ICC of each model, on one evaluation gene list. Copied from
benchmarks/crcp2d_downsampling/evaluation/cluster_nmi.py (tag r2-crcp2d-benchmark); the computation is unchanged, only imports differ and
--domain_pref keeps only the truth superpixels that also hold a single bin of the input data.

Clustering (the Fig. 2c algorithm of cluster_pickle_tree.py / cluster_cnts_tree.py, ward, k = 15, with a gene
list instead of the top-N genes): the list's values at the evaluation superpixels as float16 (predictions:
cnts-super pickles inside --mask; observed data: counts of the single-bin superpixels inside --mask);
MiniBatchKMeans(50, n_init = N_INIT_FIG2C_MBKM, random_state = SEED_FIG2C_MBKM) -> ward linkage of the 50
centroids -> bisection on the distance threshold until 15 clusters remain after clusters with < 1% of the
superpixels are reassigned to the nearest large-cluster mean. Threads pinned with repro_config.pin_threads().
NMI / ARI (sklearn, arithmetic normalisation) of each model's labels against the labels of the original data on
the same genes and superpixels (superpixels labelled in both).
ICC (fig2_icc.py algorithm): IncrementalPCA(50, batches of 4096 superpixels in row-major order, NaN -> 0) of the
list's values; per cluster and PC, ICC = between-cluster variance / (between + within-cluster variance), with
the model's own labels; reported as median (and mean) over clusters x PCs.

Output (--out): labels/<model>.pickle ((H, W) int, -1 outside), icc/<model>.npy, fig2c_nmi_icc.tsv
(one row per model; existing rows of other models are kept).
Robustness runs: --mbkm_seed s clusters the models with random_state s; --reference_labels <original labels.pickle>
keeps the reference fixed (the original data are then not re-clustered). Use a separate --out per seed (labels are
cached by model name). <out>/fig2c_params.json binds the folder to one gene list, mask, truth, k, seed and reference
(md5s); a later run into the same folder with other settings stops. The bisection must end at exactly k clusters
(the run stops otherwise).

usage:
  python paper/evaluation/cluster_nmi.py --truth_pref <TRUTH_PREF> --mask <TISSUE_MASK> --gene_list <LIST_A> \\
      --out <NMI_SEED0>/ --model armA=pred:<folder>/ --model downsampled=observed:<DOWNSAMPLED_PREF> ...
  (jobs/evaluation/cluster_nmi_*.sh build the --model arguments from results/ship/model_ids.tsv)
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import IncrementalPCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, pairwise_distances_argmin
from sklearn.preprocessing import LabelEncoder

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in ('shared', '../core', 'baselines'):           # common.py (baselines/), repro_config (core/), Moran's I (shared/)
    if os.path.join(REPO, _p) not in sys.path:
        sys.path.insert(0, os.path.join(REPO, _p))
import common as bc  # noqa: E402
from repro_config import cfg, pin_threads  # noqa: E402  (core/)


def threshold_merge(Z, km_labels, y, target, min_fraction=0.01, t_min=0.001, t_max=100.0, max_iter=50, tol=1e-5):
    """find_distance_threshold_with_merge_iterative of cluster_pickle_tree.py (same steps, no printing)."""
    n = y.shape[0]
    for _ in range(max_iter):
        t = (t_min + t_max) / 2
        lab = LabelEncoder().fit_transform(fcluster(Z, t=t, criterion='distance')[km_labels])
        u, c = np.unique(lab, return_counts=True)
        small, large = u[c < int(min_fraction * n)], u[c >= int(min_fraction * n)]
        if len(small) > 0:
            cent = np.array([y[lab == k].mean(axis=0) for k in large])
            idx = np.isin(lab, small)
            lab[idx] = large[pairwise_distances_argmin(y[idx], cent)]
            lab = LabelEncoder().fit_transform(lab)
        k = len(np.unique(lab))
        if k == target:
            return lab, t
        elif k < target:
            t_max = t
        else:
            t_min = t
        if abs(t_max - t_min) < tol:
            return lab, t
    return lab, t


def cluster(x, k=15, seed=None):
    """seed: MiniBatchKMeans random_state (default SEED_FIG2C_MBKM)."""
    seed = cfg('SEED_FIG2C_MBKM') if seed is None else seed
    km = MiniBatchKMeans(n_clusters=50, n_init=cfg('N_INIT_FIG2C_MBKM'), random_state=seed).fit(x)
    lab, t = threshold_merge(linkage(km.cluster_centers_, method='ward'), km.labels_, x, k)
    if len(np.unique(lab)) != k:   # the bisection can end at another count (e.g. the k-cluster height outside [0.001, 100])
        raise ValueError(f'clustering ended with {len(np.unique(lab))} clusters instead of {k} (threshold {t})')
    return lab, t


def icc_values(x, labels, n_components=50, batch=4096):
    n_components = min(n_components, x.shape[1])
    xf = np.nan_to_num(x.astype(np.float32), nan=0.0)
    ipca = IncrementalPCA(n_components=n_components, batch_size=batch)
    for s in range(0, len(xf), batch):
        if len(xf[s:s + batch]) >= n_components:
            ipca.partial_fit(xf[s:s + batch])
    z = np.concatenate([ipca.transform(xf[s:s + batch]) for s in range(0, len(xf), batch)])
    keep = labels != -1
    z, lab = z[keep], labels[keep]
    cl = np.unique(lab)
    between = np.var(np.array([z[lab == c].mean(0) for c in cl]), axis=0, ddof=1)
    out = []
    for c in cl:
        zc = z[lab == c]
        if len(zc) < 2:
            continue
        v = between / (between + np.var(zc, axis=0, ddof=1))
        v[~np.isfinite(v)] = 0.0
        out.extend(v.tolist())
    return np.array(out)


def model_matrix(kind, path, genes, mask, sel):
    """(n_sel, n_genes) float16 values at the selected superpixels (row-major), NaN where undefined."""
    if kind == 'pred':
        x = np.empty((int(sel.sum()), len(genes)), np.float16)
        for j, g in enumerate(genes):
            x[:, j] = np.where(mask, pickle.load(open(f'{path}cnts-super/{g}.pickle', 'rb')), np.nan)[sel]
        return x
    locs, rows = bc.load_bins(path, mask)
    img = np.full(mask.shape + (len(genes),), np.nan, np.float32)
    img[locs[:, 0], locs[:, 1]] = bc.load_counts(path, genes, rows)
    return img[sel].astype(np.float16)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--truth_pref', required=True)
    ap.add_argument('--domain_pref', default=None, help='input data prefix: keep only superpixels that also hold a single input bin')
    ap.add_argument('--mask', required=True)
    ap.add_argument('--gene_list', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--model', action='append', default=[], help='name=pred:<folder>/ or name=observed:<prefix>')
    ap.add_argument('--k', type=int, default=15)
    ap.add_argument('--mbkm_seed', type=int, default=None,
                    help='MiniBatchKMeans random_state for the models (default SEED_FIG2C_MBKM); robustness runs')
    ap.add_argument('--reference_labels', default=None,
                    help="labels pickle of the original data to use as the reference instead of clustering it (keeps the "
                         "reference fixed when --mbkm_seed varies)")
    a = ap.parse_args()
    threads = pin_threads()
    out = a.out.rstrip('/') + '/'
    os.makedirs(out + 'labels', exist_ok=True)
    os.makedirs(out + 'icc', exist_ok=True)
    genes = bc.read_lines(a.gene_list)
    mask = bc.load_mask(a.mask)
    # evaluation superpixels: mask superpixels where the original data has a single bin (as the truth in eval_metrics)
    tl, _ = bc.load_bins(a.truth_pref, mask)
    sel = np.zeros(mask.shape, bool)
    sel[tl[:, 0], tl[:, 1]] = True
    if a.domain_pref:                               # ... and a single bin of the input data
        dl, _ = bc.load_bins(a.domain_pref, mask)
        dsel = np.zeros(mask.shape, bool)
        dsel[dl[:, 0], dl[:, 1]] = True
        sel &= dsel
    print(f'{len(genes)} genes, {sel.sum()} evaluation superpixels; threads {threads}', flush=True)
    models = [(m.split('=', 1)[0], *m.split('=', 1)[1].split(':', 1)) for m in a.model]
    ref = None
    if a.reference_labels:
        ref = np.asarray(pickle.load(open(a.reference_labels, 'rb')))[sel]
        assert (ref[ref != -1] >= 0).all() and (ref != -1).any(), 'reference labels empty'
    else:
        models = [('original', 'observed', a.truth_pref)] + models
    # cached labels in <out> are bound to these settings: refuse to reuse them under other genes, mask, truth, k or seed
    fp = {'gene_list_md5': bc.md5(a.gene_list), 'mask_md5': bc.md5(a.mask), 'truth_cnts_md5': bc.md5(a.truth_pref + 'cnts.parquet'),
          'domain_cnts_md5': bc.md5(a.domain_pref + 'cnts.parquet') if a.domain_pref else None,
          'k': a.k, 'mbkm_seed': cfg('SEED_FIG2C_MBKM') if a.mbkm_seed is None else a.mbkm_seed,
          'mbkm_n_init': cfg('N_INIT_FIG2C_MBKM'), 'reference_labels_md5': bc.md5(a.reference_labels) if a.reference_labels else None}
    if os.path.exists(out + 'fig2c_params.json'):
        old_fp = json.load(open(out + 'fig2c_params.json'))
        if old_fp != fp:
            sys.exit(f'{out}fig2c_params.json differs from this run (labels cached under other settings)\n old {old_fp}\n new {fp}')
    else:
        json.dump(fp, open(out + 'fig2c_params.json', 'w'), indent=1)
    lab_file = lambda n: f"{out}labels/{n.replace('/', '__')}.pickle"
    tsv = out + 'fig2c_nmi_icc.tsv'
    old = pd.read_csv(tsv, sep='\t') if os.path.exists(tsv) else pd.DataFrame(columns=['model'])
    rows = []
    for name, kind, path in models:
        t = time.time()
        x = model_matrix(kind, path, genes, mask, sel)
        ok = ~np.isnan(x.astype(np.float32)).any(1)
        lab = np.full(len(x), -1)
        if os.path.exists(lab_file(name)):
            lab = pickle.load(open(lab_file(name), 'rb'))[sel]
        else:
            lab[ok], _ = cluster(x[ok], a.k, seed=a.mbkm_seed)
            img = np.full(mask.shape, -1)
            img[sel] = lab
            pickle.dump(img, open(lab_file(name), 'wb'))
        if name == 'original':
            ref = lab
        icc = icc_values(x[ok], lab[ok])
        np.save(f"{out}icc/{name.replace('/', '__')}.npy", icc)
        v = (ref != -1) & (lab != -1)
        rows.append({'model': name, 'mbkm_seed': cfg('SEED_FIG2C_MBKM') if a.mbkm_seed is None else a.mbkm_seed,
                     'reference': a.reference_labels or 'original data, same run', 'n_genes': len(genes), 'n_superpixels': int(v.sum()),
                     'n_clusters': len(np.unique(lab[lab != -1])),
                     'NMI': normalized_mutual_info_score(ref[v], lab[v]), 'ARI': adjusted_rand_score(ref[v], lab[v]),
                     'ICC_median': float(np.median(icc)), 'ICC_mean': float(np.mean(icc)), 'n_icc_values': len(icc),
                     'seconds': round(time.time() - t)})
        print(rows[-1], flush=True)
    new = pd.DataFrame(rows)
    res = pd.concat([old[~old['model'].isin(new['model'])], new]) if len(old) else new
    res.to_csv(tsv, sep='\t', index=False, float_format='%.6g')
    print(res.to_string(index=False))


if __name__ == '__main__':
    main()
