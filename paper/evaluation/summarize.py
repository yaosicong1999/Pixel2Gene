"""summary.tsv and paired.tsv from the per-gene scores (evaluation/run_evaluation.sh). The computations are those of
benchmarks/crcp2d_downsampling/evaluation/table_main.py (tag r2-crcp2d-benchmark); the rows, names and paths come from the arguments.

summary.tsv, one row per run (and 'original', the truth, when it was scored): the gene median of Moran's I at 8 um
(descriptive; always) and, when the runs were scored against a truth, the gene medians of Pearson, Spearman, cosine,
RMSE and MAE under both scorings (suffix _truthpos = superpixels with truth > 0, _all = every evaluation superpixel);
with --nmi_dir, NMI (Fig. 2c clustering, k = 15) as mean and SD over MiniBatchKMeans seeds 0-4 against the fixed seed-0
original-data labels (a run named *constant* is not clustered: NMI 0 by construction).
paired.tsv (only with a truth), one row per run other than the reference: per metric and scoring, the share of genes
where the run beats the reference (strictly; ties not won), the ties, and the paired two-sided Wilcoxon p (zero
differences removed). Moran's I gets no paired test.
usage: python paper/evaluation/summarize.py --out OUT --genes GENES --names n1 n2 ... [--reference n1] [--nmi_dir OUT/nmi]
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats

ACC = ['Pearson', 'Spearman', 'Cosine', 'RMSE', 'MAE']
HIGHER = {'Pearson': True, 'Spearman': True, 'Cosine': True, 'RMSE': False, 'MAE': False}
V = ['truthpos', 'all']
MORAN = ['MoranI_8um']


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--genes', required=True)
    ap.add_argument('--names', nargs='+', required=True)
    ap.add_argument('--reference', default=None)
    ap.add_argument('--nmi_dir', default=None)
    a = ap.parse_args()
    out = a.out.rstrip('/') + '/'
    genes = [l.strip() for l in open(a.genes) if l.strip()]
    pg = lambda m: pd.read_csv(f"{out}per_gene_{m.replace('/', '__')}.tsv", sep='\t').set_index('gene').reindex(genes)
    seeds = {}
    if a.nmi_dir:
        for s in range(5):
            f = f'{a.nmi_dir.rstrip("/")}/seed{s}/fig2c_nmi_icc.tsv'
            if os.path.exists(f):
                seeds[s] = pd.read_csv(f, sep='\t').drop_duplicates('model', keep='last').set_index('model')
    truth = 'Pearson_all' in pg(a.names[0]).columns          # the runs were scored against a truth
    ref = pg(a.reference) if truth and a.reference else None
    rows, pairs = [], []
    for m in (['original'] if os.path.exists(f'{out}per_gene_original.tsv') else []) + a.names:
        x = pg(m)
        r = {'run': m}
        if truth and m != 'original':
            for met in ACC:
                for v in V:
                    r[f'{met}_{v}'] = x[f'{met}_{v}'].median()
        for c in MORAN:
            r[c] = x[c].median()
        if a.nmi_dir and m != 'original':
            n = [seeds[s].loc[m, 'NMI'] for s in seeds if m in seeds[s].index]
            if 'constant' in m and not n:
                r.update({'NMI_mean': 0.0, 'NMI_SD': 0.0, 'n_seeds': 0, 'NMI_note': 'one value per gene -> one cluster; NMI = 0 by construction (not clustered)'})
            elif not n:
                r.update({'NMI_mean': np.nan, 'NMI_SD': np.nan, 'n_seeds': 0, 'NMI_note': 'not clustered'})
            else:
                r.update({'NMI_mean': np.mean(n), 'NMI_SD': np.std(n, ddof=1) if len(n) > 1 else np.nan, 'n_seeds': len(n), 'NMI_note': ''})
        rows.append(r)
        if ref is None or m in ('original', a.reference):
            continue
        p = {'run': m, 'reference': a.reference}
        for met in ACC:
            for v in V:
                c = f'{met}_{v}'
                ra, b = ref[c], x[c]
                ok = ra.notna() & b.notna()
                if not ok.any():
                    continue
                d = (b - ra)[ok] if HIGHER[met] else (ra - b)[ok]
                p[f'beats_reference_{c}'] = (d > 0).mean()
                p[f'ties_{c}'] = int((d == 0).sum())
                nz = d[d != 0]
                p[f'wilcoxon_p_{c}'] = stats.wilcoxon(nz).pvalue if len(nz) else np.nan
        pairs.append(p)
    s = pd.DataFrame(rows)
    s.to_csv(out + 'summary.tsv', sep='\t', index=False, float_format='%.6g')
    if ref is not None:
        pd.DataFrame(pairs).to_csv(out + 'paired.tsv', sep='\t', index=False, float_format='%.6g')
    with pd.option_context('display.width', 250, 'display.max_columns', 50):
        print(s.to_string(index=False, float_format=lambda v: f'{v:.3g}'))


if __name__ == '__main__':
    main()
