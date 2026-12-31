"""Supplementary tables for HIPT's gain over light smoothing, and the downsampled input against HIPT; no new scores.

Per dataset (--dataset TAG=<dataset folder>, the layout of evaluation/plot_gain_vs_expression.py):
  gain_per_gene.tsv   every evaluation gene (<dataset>/evaluation/eval-gene-names.txt): x = mean count per superpixel of the
                      downsampled input over the evaluation domain, and y = HIPT's Pearson (truth > 0) minus the higher of
                      gaussian 8 um and gaussian 16 um, both exactly as plot_gain_vs_expression.py (gene_table, bins: the
                      same 10 equal-count bins of x as gain_bins.tsv); Pearson (truth > 0 and all) of HIPT, gaussian 8 um,
                      gaussian 16 um and the downsampled input from <dataset>/evaluation/per_gene_*.tsv; which gaussian is
                      the better one (truth > 0; ties -> 8 um).
  outlier_genes.tsv   the rows of gain_per_gene.tsv with y < -0.2.
  downsampled_medians.tsv
                      per dataset: median Pearson of the downsampled input over the evaluation genes (truth > 0 and all),
                      and how many outlier genes have a downsampled Pearson (truth > 0) >= 0.46.
  allgenes_input_vs_hipt.tsv
                      all predicted genes (<dataset>/evaluation_allgenes/per_gene_{run_hipt,downsampled}.tsv): Pearson of
                      the downsampled input and of HIPT, truth > 0 and all, their difference (input - HIPT), and whether
                      the input is better.
  allgenes_input_vs_hipt_summary.tsv
                      per dataset and scoring: genes, genes where the input is better, and the 20 genes with the
                      largest input - HIPT difference.
usage: python paper/evaluation/gain_tables.py --dataset crc=<CRC dataset> --dataset mb=<MB dataset> --out <folder>
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plot_gain_vs_expression as pg  # noqa: E402  (gene_table, bins: the definitions of x, y and the bins)

RUNS = (('hipt', 'run_hipt'), ('gaussian_8um', 'run_gaussian_8um'), ('gaussian_16um', 'run_gaussian_16um'),
        ('downsampled', 'downsampled'))
THRESHOLD = -0.2
INPUT_LEVEL = 0.46
N_TOP = 20


def per_gene(path, genes):
    return pd.read_csv(path, sep='\t').set_index('gene').loc[genes]


def gain_table(d):
    t, n_dom = pg.gene_table(d)
    t, _ = pg.bins(t)
    ev = d.rstrip('/') + '/evaluation/'
    genes = list(t.gene)
    for lab, run in RUNS:
        q = per_gene(ev + f'per_gene_{run}.tsv', genes)
        for sc in ('truthpos', 'all'):
            t[f'Pearson_{sc}_{lab}'] = q[f'Pearson_{sc}'].to_numpy()
    assert np.allclose(t.pearson_hipt, t.Pearson_truthpos_hipt)   # gene_table read the same column
    t['better_gaussian'] = np.where(t.Pearson_truthpos_gaussian_16um > t.Pearson_truthpos_gaussian_8um, 'gaussian_16um', 'gaussian_8um')
    cols = ['gene', 'x_mean_count'] + [f'Pearson_{sc}_{lab}' for lab, _ in RUNS for sc in ('truthpos', 'all')] + \
           ['pearson_best_gaussian', 'better_gaussian', 'y_gain', 'bin']
    return t[cols].rename(columns={'x_mean_count': 'mean_input_count', 'pearson_best_gaussian': 'Pearson_truthpos_best_gaussian'}), n_dom


def allgenes(d):
    ag = d.rstrip('/') + '/evaluation_allgenes/'
    h = pd.read_csv(ag + 'per_gene_run_hipt.tsv', sep='\t').set_index('gene')
    x = pd.read_csv(ag + 'per_gene_downsampled.tsv', sep='\t').set_index('gene').loc[h.index]
    t = pd.DataFrame({'gene': h.index})
    for sc in ('truthpos', 'all'):
        t[f'Pearson_{sc}_downsampled'] = x[f'Pearson_{sc}'].to_numpy()
        t[f'Pearson_{sc}_hipt'] = h[f'Pearson_{sc}'].to_numpy()
        t[f'diff_{sc}_input_minus_hipt'] = t[f'Pearson_{sc}_downsampled'] - t[f'Pearson_{sc}_hipt']
        t[f'input_better_{sc}'] = t[f'diff_{sc}_input_minus_hipt'] > 0
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', action='append', required=True, help='TAG=<dataset folder>')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = a.out.rstrip('/') + '/'
    os.makedirs(out, exist_ok=True)
    gains, meds, alls, summ = [], [], [], []
    for spec in a.dataset:
        tag, d = spec.split('=', 1)
        name = os.path.basename(d.rstrip('/'))
        t, n_dom = gain_table(d)
        t.insert(0, 'dataset', name)
        gains.append(t)
        o = t[t.y_gain < THRESHOLD]
        meds.append({'dataset': name, 'n_genes': len(t), 'n_domain_superpixels': n_dom,
                     'median_Pearson_truthpos_downsampled': t.Pearson_truthpos_downsampled.median(),
                     'median_Pearson_all_downsampled': t.Pearson_all_downsampled.median(),
                     'median_Pearson_truthpos_hipt': t.Pearson_truthpos_hipt.median(),
                     'n_outliers': len(o), f'n_outliers_downsampled_truthpos_ge_{INPUT_LEVEL}': int((o.Pearson_truthpos_downsampled >= INPUT_LEVEL).sum())})
        g = allgenes(d)
        g.insert(0, 'dataset', name)
        alls.append(g)
        for sc in ('truthpos', 'all'):
            top = g.sort_values(f'diff_{sc}_input_minus_hipt', ascending=False).head(N_TOP)
            summ.append({'dataset': name, 'scoring': sc, 'n_genes': len(g), 'n_input_better': int(g[f'input_better_{sc}'].sum()),
                         'pct_input_better': 100 * float(g[f'input_better_{sc}'].mean()),
                         f'top{N_TOP}_input_minus_hipt': ', '.join(f'{r.gene} ({r[f"diff_{sc}_input_minus_hipt"]:+.3f})' for _, r in top.iterrows())})
    gt = pd.concat(gains, ignore_index=True)
    gt.to_csv(out + 'gain_per_gene.tsv', sep='\t', index=False, float_format='%.6g')
    gt[gt.y_gain < THRESHOLD].sort_values(['dataset', 'y_gain']).to_csv(out + 'outlier_genes.tsv', sep='\t', index=False, float_format='%.6g')
    pd.DataFrame(meds).to_csv(out + 'downsampled_medians.tsv', sep='\t', index=False, float_format='%.6g')
    pd.concat(alls, ignore_index=True).to_csv(out + 'allgenes_input_vs_hipt.tsv', sep='\t', index=False, float_format='%.6g')
    pd.DataFrame(summ).to_csv(out + 'allgenes_input_vs_hipt_summary.tsv', sep='\t', index=False, float_format='%.6g')
    pd.set_option('display.width', 250)
    print(gt[gt.y_gain < THRESHOLD].sort_values(['dataset', 'y_gain'])[['dataset', 'gene', 'mean_input_count', 'Pearson_truthpos_hipt', 'Pearson_truthpos_best_gaussian', 'better_gaussian', 'y_gain', 'Pearson_truthpos_downsampled', 'Pearson_all_downsampled', 'bin']].to_string(index=False))
    print(pd.DataFrame(meds).to_string(index=False))
    for r in summ:
        print(r)


if __name__ == '__main__':
    main()
