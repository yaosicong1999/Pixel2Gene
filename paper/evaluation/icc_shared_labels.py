"""Supp. Fig. 2a, shared-label version: cluster ICC of every model with ONE grouping, the Fig. 2c clusters of the
original (full-depth) data, instead of each model's own clusters (evaluation/cluster_nmi.py).

With its own labels a model is scored on how compact its own clusters are, which favours smooth outputs. With the
original data's clusters every model is scored on the same groups: how well its values separate the true expression
domains (between-cluster variance) relative to the variation inside them. A fixed grouping has a reference, the
original data's own ICC under it: a model far above the original has flattened the variation within domains, far below
has blurred the domains. So besides the ICC we report, per model, the median absolute difference of its 750
(cluster x PC) ICC values from the original's.
Axes: --pca original (default) projects every model on the principal axes of the ORIGINAL data (IncrementalPCA fitted
once), so the per-(cluster, PC) values of all models refer to the same directions and can be compared one to one
(each axis's ICC is a variance ratio, unchanged by a model's own scale or offset); --pca own fits the PCA per model as
cluster_nmi.py does.

Otherwise as cluster_nmi.py (imported): values of the gene list at the evaluation superpixels (model_matrix),
IncrementalPCA to 50 components (batches of 4096, NaN -> 0), ICC = between / (between + within) per cluster and PC.
Labels: --labels, the original data's labels of a cluster_nmi.py run (labels/original.pickle, (H, W), -1 outside); the
evaluation superpixels must be those of that run (same truth, domain and mask), checked by their count.

usage:
  python paper/evaluation/icc_shared_labels.py --truth_pref <TRUTH> --domain_pref <INPUT> --mask <mask> --gene_list <genes> \\
      --labels <nmi/seed0/labels/original.pickle> --model hipt=pred:<qc>/ --model downsampled=observed:<INPUT> ... --out <dir>
Writes <out>/icc_shared_labels_<pca>.tsv and <out>/icc_<pca>/<model>.npy. A model whose path does not exist is skipped (printed).
"""
import argparse
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cluster_nmi import bc, icc_values, model_matrix, pin_threads  # noqa: E402
from sklearn.decomposition import IncrementalPCA  # noqa: E402


def fit_ipca(x, n_components=50, batch=4096):
    xf = np.nan_to_num(x.astype(np.float32), nan=0.0)
    ipca = IncrementalPCA(n_components=min(n_components, x.shape[1]), batch_size=batch)
    for s in range(0, len(xf), batch):
        if len(xf[s:s + batch]) >= ipca.n_components:
            ipca.partial_fit(xf[s:s + batch])
    return ipca


def icc_on_axes(x, labels, ipca, batch=4096):
    """icc_values of cluster_nmi.py on given axes: ICC per cluster and PC, same formula and order."""
    xf = np.nan_to_num(x.astype(np.float32), nan=0.0)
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--truth_pref', required=True)
    ap.add_argument('--domain_pref', default=None)
    ap.add_argument('--mask', required=True)
    ap.add_argument('--gene_list', required=True)
    ap.add_argument('--labels', required=True, help='labels/original.pickle of a cluster_nmi.py run')
    ap.add_argument('--model', action='append', default=[], help='name=pred:<folder>/ or name=observed:<prefix>')
    ap.add_argument('--pca', choices=['original', 'own'], default='original')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    pin_threads()
    out = a.out.rstrip('/') + '/'
    os.makedirs(f'{out}icc_{a.pca}', exist_ok=True)
    genes = bc.read_lines(a.gene_list)
    mask = bc.load_mask(a.mask)
    tl, _ = bc.load_bins(a.truth_pref, mask)
    sel = np.zeros(mask.shape, bool)
    sel[tl[:, 0], tl[:, 1]] = True
    if a.domain_pref:
        dl, _ = bc.load_bins(a.domain_pref, mask)
        d = np.zeros(mask.shape, bool)
        d[dl[:, 0], dl[:, 1]] = True
        sel &= d
    img = np.asarray(pickle.load(open(a.labels, 'rb')))
    assert img.shape == mask.shape, f'labels {img.shape}, mask {mask.shape}'
    lab = img[sel]
    n_lab = int(((img != -1)).sum())
    print(f'{len(genes)} genes, {int(sel.sum())} evaluation superpixels, {n_lab} labelled in {a.labels}', flush=True)
    if n_lab != int(sel.sum()):
        sys.exit('the labels were made on other evaluation superpixels (truth, domain or mask differ)')

    models = [('original', 'observed', a.truth_pref)] + [(m.split('=', 1)[0], *m.split('=', 1)[1].split(':', 1)) for m in a.model]
    rows, ref, axes = [], None, None
    for name, kind, path in models:
        if not os.path.exists(path if kind == 'pred' else path + 'cnts.parquet'):
            print(f'{name}: {path} not found, skipped', flush=True)
            continue
        x = model_matrix(kind, path, genes, mask, sel)
        ok = ~np.isnan(x.astype(np.float32)).any(1)
        if (~ok & (lab != -1)).any():
            print(f'{name}: undefined at {int((~ok & (lab != -1)).sum())} labelled superpixels (left out)', flush=True)
        if a.pca == 'own':
            icc = icc_values(x[ok], lab[ok])
        else:
            if axes is None:            # the original comes first: its axes are used for every model
                axes = fit_ipca(x[ok])
            icc = icc_on_axes(x[ok], lab[ok], axes)
        np.save(f"{out}icc_{a.pca}/{name.replace('/', '__')}.npy", icc)
        if name == 'original':
            ref = icc
        row = {'model': name, 'pca': a.pca, 'n_superpixels': int((ok & (lab != -1)).sum()), 'ICC_median': float(np.median(icc)),
               'ICC_mean': float(np.mean(icc)), 'n_icc_values': len(icc)}
        if ref is not None and len(ref) == len(icc):
            row['median_abs_diff_from_original'] = float(np.median(np.abs(icc - ref)))
            row['ICC_median_ratio_to_original'] = float(np.median(icc) / np.median(ref))
        rows.append(row)
        print(row, flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(f'{out}icc_shared_labels_{a.pca}.tsv', sep='\t', index=False, float_format='%.6g')
    print(res.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
