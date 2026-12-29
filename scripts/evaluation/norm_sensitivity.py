"""Normalisation sensitivity of RMSE / MAE / cosine (and of Pearson / Spearman) on the current runs; no new predictions.

The seven normalisations are those of the response letter's analysis (benchmarks/crcp2d_downsampling/evaluation/
normalisation_compare.py, tag r2-crcp2d-benchmark), applied per gene to the truth vector and to the map vector in the
same way, with statistics over the scored superpixels:
  N0 raw values      N1 / sum (the evaluator's default)      N2 / max      N3 (x - min) / (max - min)
  N4 (x - mean) / SD (ddof 0)      N5 log1p(x)
  N6 per-superpixel library size: each superpixel scaled to the median superpixel total of that map, then log1p. Totals
     = sum over the evaluation genes of the clipped values (the letter's version summed a 544-gene list, which no longer
     exists; every map holds the evaluation genes); median over the evaluation superpixels; a total of 0 stays 0.
As evaluation/score_per_gene.py: truth and map clipped to [0, max of the truth over the evaluation superpixels]; scorings
truth > 0 and all. Superpixels: the evaluation domain (labels >= 0 in evaluation/nmi/seed0/labels/original.pickle).
A normalisation is undefined (NaN) for a vector whose statistic is zero (sum, max, range or SD); an undefined truth makes
every model undefined for that gene. Metrics: Pearson, Spearman (NaN for a constant map), cosine, RMSE, MAE.

Models: the 13 rows of Table R1-1 (HIPT, downsampled input, constant, gaussian 8/16/32 um, spatial kNN 9/25/49,
histology kNN 10/50/100, Sprod) from the dataset folder.
usage: python evaluation/norm_sensitivity.py <dataset folder> <out folder> [--genes N] [--workers W]
Writes <out>per_gene_norms.tsv.gz, ranks.tsv (median per model / normalisation / scoring and rank, 1 = best),
hipt_ranks.tsv (one row per normalisation, N1 first), corr_change_vs_N1.tsv (per normalisation, metric and scoring: the
largest change of a gene's Pearson / Spearman relative to N1 and how many genes change by > 1e-6),
corr_medians_N1_N5_N6.tsv (median Pearson / Spearman per model and their ranks), bin_totals.tsv, params.json.
N1 is the reference (the main tables); the other six are a sensitivity analysis.
"""
import argparse
import json
import os
import pickle
import sys
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy import stats

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, 'baselines'))
import common as bc  # noqa: E402

NORMS = ['N0', 'N1', 'N2', 'N3', 'N4', 'N5', 'N6']
NORM_NAMES = {'N0': 'none', 'N1': '/ sum', 'N2': '/ max', 'N3': 'min-max', 'N4': 'z-score', 'N5': 'log1p',
              'N6': 'library size + log1p'}
METRICS = ['Pearson', 'Spearman', 'Cosine', 'RMSE', 'MAE']
HIGHER = {'Pearson': True, 'Spearman': True, 'Cosine': True, 'RMSE': False, 'MAE': False}
G = {}


def models(d):
    return [('HIPT', 'pred', d + 'run/qc_predict_hipt/qc/'), ('downsampled', 'observed', d + 'inputs/'),
            ('constant', 'pred', d + 'run_constant/'), ('gaussian 8 um', 'pred', d + 'run_gaussian_8um/'),
            ('gaussian 16 um', 'pred', d + 'run_gaussian_16um/'), ('gaussian 32 um', 'pred', d + 'run_gaussian_32um/'),
            ('spatial kNN k9', 'pred', d + 'run_spatialknn_k9/'), ('spatial kNN k25', 'pred', d + 'run_spatialknn_k25/'),
            ('spatial kNN k49', 'pred', d + 'run_spatialknn_k49/'), ('histology kNN k10', 'pred', d + 'run_histknn_k10/'),
            ('histology kNN k50', 'pred', d + 'run_histknn_k50/'), ('histology kNN k100', 'pred', d + 'run_histknn_k100/'),
            ('Sprod', 'pred', d + 'run_sprod/')]


def setup(d):
    import glob
    lab = np.asarray(pickle.load(open(d + 'evaluation/nmi/seed0/labels/original.pickle', 'rb')))
    dom = lab >= 0
    mask = bc.load_mask(d + 'run/mask-small-locs_hs.png')
    truth = glob.glob(d + 'inputs_original/*cnts.parquet')[0][:-len('cnts.parquet')]
    tl, trows = bc.load_bins(truth, mask)
    keep = dom[tl[:, 0], tl[:, 1]]
    tl, trows = tl[keep], trows[keep]                     # truth superpixels of the domain (row-major)
    dl, drows = bc.load_bins(d + 'inputs/', mask)
    pos = np.full(mask.shape, -1); pos[dl[:, 0], dl[:, 1]] = np.arange(len(dl))
    drows_at = drows[pos[tl[:, 0], tl[:, 1]]]             # input rows at the same superpixels
    assert len(tl) == dom.sum() and (pos[tl[:, 0], tl[:, 1]] >= 0).all()
    return {'truth': truth, 'mask': mask, 'tl': tl, 'trows': trows, 'drows': drows_at, 'models': models(d)}


def values(kind, path, gene):
    s = G['s']
    if kind == 'pred':
        img = pickle.load(open(f'{path}cnts-super/{gene}.pickle', 'rb')).astype(np.float64)
        x = img[s['tl'][:, 0], s['tl'][:, 1]]
    else:
        x = pd.read_parquet(path + 'cnts.parquet', columns=[gene]).to_numpy(np.float64)[:, 0][s['drows']]
    assert not np.isnan(x).any(), f'{path} {gene}: undefined at an evaluation superpixel'
    return x


def truth_values(gene):
    s = G['s']
    return pd.read_parquet(s['truth'] + 'cnts.parquet', columns=[gene]).to_numpy(np.float64)[:, 0][s['trows']]


def norm(v, n, f=None):
    if n == 'N0':
        return v
    if n == 'N1':
        s = v.sum(); return v / s if s > 0 else None
    if n == 'N2':
        m = v.max(); return v / m if m > 0 else None
    if n == 'N3':
        lo, hi = v.min(), v.max(); return (v - lo) / (hi - lo) if hi > lo else None
    if n == 'N4':
        sd = v.std(); return (v - v.mean()) / sd if sd > 0 else None
    if n == 'N5':
        return np.log1p(v)
    if n == 'N6':
        return np.log1p(v * f)


def mets(t, p):
    if t is None or p is None or len(t) < 2:
        return {k: np.nan for k in METRICS}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        nt, npn = np.linalg.norm(t), np.linalg.norm(p)
        return {'Pearson': stats.pearsonr(t, p)[0] if np.ptp(p) > 0 else np.nan,
                'Spearman': stats.spearmanr(t, p)[0] if np.ptp(p) > 0 else np.nan,
                'Cosine': np.dot(t, p) / (nt * npn) if nt > 0 and npn > 0 else np.nan,
                'RMSE': np.sqrt(np.mean((t - p) ** 2)), 'MAE': np.mean(np.abs(t - p))}


def totals_one(gene):
    t = truth_values(gene); thr = t.max()
    out = {'truth': np.clip(t, 0, thr)}
    for lab, kind, path in G['s']['models']:
        out[lab] = np.clip(values(kind, path, gene), 0, thr)
    return out


def work(gene):
    t_all = truth_values(gene); thr = t_all.max(); t_all = np.clip(t_all, 0, thr)
    preds = {lab: np.clip(values(kind, path, gene), 0, thr) for lab, kind, path in G['s']['models']}
    out = []
    for scoring in ('truthpos', 'all'):
        sel = t_all != 0 if scoring == 'truthpos' else np.ones(len(t_all), bool)
        for n in NORMS:
            tn = norm(t_all[sel], n, G['f']['truth'][sel] if n == 'N6' else None)
            for lab, _, _ in G['s']['models']:
                pn = norm(preds[lab][sel], n, G['f'][lab][sel] if n == 'N6' else None)
                out.append({'gene': gene, 'scoring': scoring, 'norm': n, 'model': lab, 'n_bins': int(sel.sum()),
                            'truth_norm_undefined': tn is None, 'map_norm_undefined': pn is None, **mets(tn, pn)})
    return out


def init(state):
    G.update(state)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dataset'); ap.add_argument('out')
    ap.add_argument('--genes', type=int, default=0, help='test: only the first N evaluation genes')
    ap.add_argument('--workers', type=int, default=16)
    a = ap.parse_args()
    d = a.dataset.rstrip('/') + '/'; out = a.out.rstrip('/') + '/'
    os.makedirs(out, exist_ok=True)
    genes = bc.read_lines(d + 'evaluation/eval-gene-names.txt')
    gsel = genes[:a.genes] if a.genes else genes
    s = setup(d)
    labs = ['truth'] + [m[0] for m in s['models']]
    with Pool(a.workers, initializer=init, initargs=({'s': s},)) as p:     # N6 totals over all evaluation genes
        tot = {k: np.zeros(len(s['tl'])) for k in labs}
        for r in p.imap_unordered(totals_one, genes, chunksize=4):
            for k in labs:
                tot[k] += r[k]
    f = {k: np.where(t > 0, np.median(t) / np.where(t > 0, t, 1), 0.0) for k, t in tot.items()}
    pd.DataFrame([{'map': k, 'median_total': float(np.median(t)), 'zero_total_superpixels': int((t == 0).sum())} for k, t in tot.items()]
                 ).to_csv(out + 'bin_totals.tsv', sep='\t', index=False, float_format='%.6g')
    with Pool(a.workers, initializer=init, initargs=({'s': s, 'f': f},)) as p:
        rows = [r for rr in p.imap_unordered(work, gsel, chunksize=1) for r in rr]
    df = pd.DataFrame(rows)
    df.to_csv(out + 'per_gene_norms.tsv.gz', sep='\t', index=False, float_format='%.10g')

    # medians and ranks (1 = best; a model whose median is undefined is NA and not ranked)
    med = df.groupby(['scoring', 'norm', 'model'])[METRICS].median().reset_index()
    for m in METRICS:
        med[f'{m}_rank'] = med.groupby(['scoring', 'norm'])[m].rank(ascending=not HIGHER[m], method='min')
    med.to_csv(out + 'ranks.tsv', sep='\t', index=False, float_format='%.6g')
    order = ['N1'] + [n for n in NORMS if n != 'N1']          # N1 (the evaluator's default) is the reference
    rows = []
    for n in order:
        r = {'norm': n, 'normalisation': NORM_NAMES[n]}
        for sc in ('truthpos', 'all'):
            q = med[(med.norm == n) & (med.scoring == sc)].set_index('model')
            for m in ('RMSE', 'MAE', 'Cosine'):
                r[f'HIPT_rank_{m}_{sc}'] = q.at['HIPT', f'{m}_rank']
                ok = q[m].dropna()
                r[f'best_{m}_{sc}'] = (ok.idxmax() if HIGHER[m] else ok.idxmin()) if len(ok) else 'NA'
                r[f'n_ranked_{m}_{sc}'] = int(q[f'{m}_rank'].notna().sum())
        rows.append(r)
    pd.DataFrame(rows).to_csv(out + 'hipt_ranks.tsv', sep='\t', index=False)
    # correlation change relative to N1, per normalisation, metric and scoring
    cc = []
    for m in ('Pearson', 'Spearman'):
        w = df.pivot_table(index=['gene', 'scoring', 'model'], columns='norm', values=m, dropna=False)
        for sc in ('truthpos', 'all'):
            ws = w.xs(sc, level='scoring')
            for n in order[1:]:
                dd = (ws[n] - ws['N1']).abs()
                undefined = ws[n].isna() & ws['N1'].notna()
                big = dd > 1e-6
                cc.append({'metric': m, 'scoring': sc, 'norm': n, 'normalisation': NORM_NAMES[n],
                           'max_abs_change_vs_N1': float(dd.max()) if dd.notna().any() else np.nan,
                           'genes_changed_gt_1e-6': int(big.groupby(level='gene').any().sum()),
                           'gene_model_pairs_changed_gt_1e-6': int(big.sum()),
                           'pairs_undefined_here_defined_under_N1': int(undefined.sum()),
                           'n_genes': int(ws.index.get_level_values('gene').nunique())})
    pd.DataFrame(cc).to_csv(out + 'corr_change_vs_N1.tsv', sep='\t', index=False, float_format='%.6g')
    # median Pearson / Spearman and HIPT's rank under N1 (reference), N5 and N6
    cr = med[med.norm.isin(['N1', 'N5', 'N6'])][['scoring', 'norm', 'model', 'Pearson', 'Spearman', 'Pearson_rank', 'Spearman_rank']]
    cr.to_csv(out + 'corr_medians_N1_N5_N6.tsv', sep='\t', index=False, float_format='%.6g')
    json.dump({'dataset': d, 'genes': len(gsel), 'superpixels': int(len(s['tl'])), 'norms': NORM_NAMES,
               'models': [m[0] for m in s['models']], 'code': bc.code_info([os.path.abspath(__file__), bc.__file__])},
              open(out + 'params.json', 'w'), indent=1)
    print(pd.DataFrame(rows).to_string(index=False)); print(pd.DataFrame(cc).to_string(index=False))
    print(cr[cr.model == 'HIPT'].to_string(index=False))


if __name__ == '__main__':
    main()
