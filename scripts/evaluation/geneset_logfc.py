"""Cluster marker fold changes of each method against the original data (R3 #7/8, part b); no GPU.

Clusters: the fixed reference of the gene-set analysis, i.e. the original data clustered on all predicted genes at
MiniBatchKMeans seed 0 (--labels, <dataset>/evaluation_genesets/ALL/ref_same/seed0/labels/original.pickle; -1 outside
the evaluation superpixels). Genes: --genes (all predicted genes), grouped into expression thirds by the column
`group` (high / medium / low) of <dataset>/evaluation_allgenes/predictability/per_gene.tsv.
Values per method at the evaluation superpixels, read as evaluation/cluster_nmi.py does (model_matrix: float16):
original = counts of the full-depth data (--truth_pref), downsampled = counts of the input (--input_pref), and the
prediction maps (--model name=<folder with cnts-super/>).

Per method, gene and reference cluster c:
  log2FC = log2((mean over the superpixels of c + eps) / (mean over all other evaluation superpixels + eps)),
  eps = 0.01 x the gene's mean over all evaluation superpixels for that method.
Per method other than original and per expression third (and all genes), against the original's log2FC:
  pooled_pearson / pooled_spearman   over all gene x cluster pairs;
  median_cluster_pearson / _spearman per cluster over the genes of the third, median over clusters;
  direction_agreement                share of the pairs with |original log2FC| >= 1 whose log2FC has the same sign
                                     (n_pairs_abs_ge1 pairs);
  marker_overlap_mean / _median      per cluster, the number of genes shared by the top 20 of the method and of the
                                     original (largest log2FC within the third), mean and median over clusters.
Writes to --out: log2fc_<method>.tsv (genes x clusters), cluster_sizes.tsv, summary.tsv, marker_overlap.tsv
(per method, third and cluster), params.json.
usage: python evaluation/geneset_logfc.py --labels <ALL/ref_same/seed0/labels/original.pickle> --genes <ALL/genes.txt>
         --groups <evaluation_allgenes/predictability/per_gene.tsv> --truth_pref <inputs_original/X-> --input_pref <inputs/>
         --mask <run/mask-small-locs_hs.png> --model run_hipt=<run/qc_predict_hipt/qc/> --model run_gaussian_8um=<run_gaussian_8um/>
         --out <dataset>/evaluation_genesets/logfc/
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
from scipy import sparse, stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cluster_nmi as cn  # noqa: E402  (model_matrix, and through it baselines/common.py)

EPS_FRACTION = 0.01
FC_LEVEL = 1.0
N_TOP = 20
THIRDS = ('high', 'medium', 'low', 'all')


def log2fc(x, lab):
    """x: (n, g) float16 values at the evaluation superpixels, lab: (n,) clusters 0..K-1 -> (K, g) log2FC, (g,) eps."""
    K = int(lab.max()) + 1
    n = len(lab)
    M = sparse.csr_matrix((np.ones(n), (lab, np.arange(n))), shape=(K, n))
    size = np.asarray(M.sum(1)).ravel()
    tot = np.zeros(x.shape[1])
    s_in = np.zeros((K, x.shape[1]))
    for s in range(0, x.shape[1], 250):
        xs = x[:, s:s + 250].astype(np.float64)
        tot[s:s + 250] = xs.sum(0)
        s_in[:, s:s + 250] = M @ xs
    mean_all = tot / n
    eps = EPS_FRACTION * mean_all
    m_in = s_in / size[:, None]
    m_out = (tot[None, :] - s_in) / (n - size)[:, None]
    return np.log2((m_in + eps) / (m_out + eps)), eps, size


def compare(fc, ref, genes_idx):
    a, b = fc[:, genes_idx], ref[:, genes_idx]
    fa, fb = a.ravel(), b.ravel()
    ok = np.isfinite(fa) & np.isfinite(fb)
    r = {'n_genes': len(genes_idx), 'n_pairs': int(ok.sum()),
         'pooled_pearson': stats.pearsonr(fa[ok], fb[ok])[0], 'pooled_spearman': stats.spearmanr(fa[ok], fb[ok])[0]}
    cp, cs = [], []
    for c in range(a.shape[0]):
        o = np.isfinite(a[c]) & np.isfinite(b[c])
        cp.append(stats.pearsonr(a[c, o], b[c, o])[0])
        cs.append(stats.spearmanr(a[c, o], b[c, o])[0])
    r['median_cluster_pearson'] = float(np.median(cp))
    r['median_cluster_spearman'] = float(np.median(cs))
    big = ok & (np.abs(fb) >= FC_LEVEL)
    r['n_pairs_abs_ge1'] = int(big.sum())
    r['direction_agreement'] = float((np.sign(fa[big]) == np.sign(fb[big])).mean()) if big.any() else np.nan
    ov = []
    for c in range(a.shape[0]):
        ta = set(np.argsort(-a[c], kind='stable')[:N_TOP])
        tb = set(np.argsort(-b[c], kind='stable')[:N_TOP])
        ov.append(len(ta & tb))
    r['marker_overlap_mean'] = float(np.mean(ov))
    r['marker_overlap_median'] = float(np.median(ov))
    return r, ov


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--labels', required=True)
    ap.add_argument('--genes', required=True)
    ap.add_argument('--groups', required=True)
    ap.add_argument('--truth_pref', required=True)
    ap.add_argument('--input_pref', required=True)
    ap.add_argument('--mask', required=True)
    ap.add_argument('--model', action='append', default=[], help='name=<prediction folder with cnts-super/>')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = a.out.rstrip('/') + '/'
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    genes = cn.bc.read_lines(a.genes)
    grp = pd.read_csv(a.groups, sep='\t').set_index('gene')['group'].reindex(genes)
    assert grp.notna().all(), 'genes without an expression group'
    mask = cn.bc.load_mask(a.mask)
    img = np.asarray(pickle.load(open(a.labels, 'rb')))
    assert img.shape == mask.shape
    sel = img >= 0
    lab = img[sel]
    K = int(lab.max()) + 1
    print(f'{len(genes)} genes, {int(sel.sum())} evaluation superpixels, {K} reference clusters', flush=True)
    methods = [('original', 'observed', a.truth_pref), ('downsampled', 'observed', a.input_pref)] + \
              [(m.split('=', 1)[0], 'pred', m.split('=', 1)[1].rstrip('/') + '/') for m in a.model]
    fcs, eps_tab = {}, {}
    for name, kind, path in methods:
        x = cn.model_matrix(kind, path, genes, mask, sel)
        nan = np.isnan(x.astype(np.float32))
        if nan.any():
            raise ValueError(f'{name}: {int(nan.sum())} missing values at the evaluation superpixels')
        fc, eps, size = log2fc(x, lab)
        del x
        fcs[name] = fc
        eps_tab[name] = eps
        pd.DataFrame(fc.T, index=pd.Index(genes, name='gene'), columns=[f'cluster_{c}' for c in range(K)]).to_csv(
            out + f'log2fc_{name}.tsv', sep='\t', float_format='%.6g')
        print(f'{name}: log2FC range {np.nanmin(fc):.2f} .. {np.nanmax(fc):.2f} ({time.time() - t0:.0f} s)', flush=True)
    pd.DataFrame({'cluster': range(K), 'n_superpixels': size.astype(int)}).to_csv(out + 'cluster_sizes.tsv', sep='\t', index=False)
    pd.DataFrame(eps_tab, index=pd.Index(genes, name='gene')).to_csv(out + 'eps.tsv', sep='\t', float_format='%.6g')
    rows, ovr = [], []
    g = grp.to_numpy()
    for name, _, _ in methods[1:]:
        for th in THIRDS:
            idx = np.arange(len(genes)) if th == 'all' else np.flatnonzero(g == th)
            r, ov = compare(fcs[name], fcs['original'], idx)
            rows.append({'method': name, 'third': th, **r})
            ovr += [{'method': name, 'third': th, 'cluster': c, 'n_superpixels': int(size[c]), 'top20_overlap': v} for c, v in enumerate(ov)]
    summ = pd.DataFrame(rows)
    summ.to_csv(out + 'summary.tsv', sep='\t', index=False, float_format='%.6g')
    pd.DataFrame(ovr).to_csv(out + 'marker_overlap.tsv', sep='\t', index=False)
    json.dump({'labels': a.labels, 'labels_md5': cn.bc.md5(a.labels), 'genes': a.genes, 'genes_md5': cn.bc.md5(a.genes),
               'groups': a.groups, 'truth_pref': a.truth_pref, 'input_pref': a.input_pref, 'mask': a.mask,
               'models': a.model, 'eps_fraction': EPS_FRACTION, 'fc_level': FC_LEVEL, 'n_top': N_TOP,
               'n_superpixels': int(sel.sum()), 'n_clusters': K, 'seconds': round(time.time() - t0)},
              open(out + 'params.json', 'w'), indent=1)
    pd.set_option('display.width', 250)
    print(summ.round(3).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
