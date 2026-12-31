"""Tables of the baseline parameter sweep (evaluation/run_evaluation.sh run on the sweep maps), per dataset.

Reads <sweep>summary.tsv, per_gene_<run>.tsv, nmi/seed0/fig2c_nmi_icc.tsv (optional) and, for the reproduction check,
<dataset>/evaluation/. Families from the run names: run_gaussian_<um>um, run_spatialknn_k<k>, run_histknn_k<k>; HIPT = run_hipt.
Writes <sweep>report/:
  reproduce.tsv  the settings already in the main evaluation: every summary.tsv column and per_gene table compared
  best.tsv       per family and Pearson / Spearman (truth > 0, all): the best setting (highest median), its median, HIPT's
                 median, % (n) of genes where HIPT is strictly better (genes with both values defined), the two-sided
                 Wilcoxon p of paired.tsv, and whether the best setting is at an end of the grid
  beats.tsv      every setting whose median beats HIPT's in any accuracy column of summary.tsv or in NMI (seed 0)
  settings.tsv   every setting: all summary.tsv columns, NMI (seed 0)
usage: python paper/evaluation/sweep_report.py <dataset folder> [--sweep <folder>]   (default <dataset>/evaluation_sweep/)
"""
import argparse
import os
import re

import numpy as np
import pandas as pd

ACC = ['Pearson_truthpos', 'Pearson_all', 'Spearman_truthpos', 'Spearman_all', 'Cosine_truthpos', 'Cosine_all',
       'RMSE_truthpos', 'RMSE_all', 'MAE_truthpos', 'MAE_all']
HIGHER = lambda c: not c.startswith(('RMSE', 'MAE'))
FAM = [('gaussian', r'^run_gaussian_([\d.]+)um$', 'σ (µm)'), ('spatial kNN', r'^run_spatialknn_k(\d+)$', 'k'),
       ('histology kNN', r'^run_histknn_k(\d+)$', 'k')]


def family(run):
    for f, rx, unit in FAM:
        m = re.match(rx, run)
        if m:
            return f, float(m.group(1)), unit
    return None, None, None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dataset')
    ap.add_argument('--sweep', default=None)
    a = ap.parse_args()
    d = a.dataset.rstrip('/') + '/'
    sw = (a.sweep or d + 'evaluation_sweep/').rstrip('/') + '/'
    out = sw + 'report/'
    os.makedirs(out, exist_ok=True)
    S = pd.read_csv(sw + 'summary.tsv', sep='\t').set_index('run')
    nmi_f = sw + 'nmi/seed0/fig2c_nmi_icc.tsv'
    nmi = pd.read_csv(nmi_f, sep='\t').drop_duplicates('model', keep='last').set_index('model')['NMI'] if os.path.exists(nmi_f) else pd.Series(dtype=float)
    P = pd.read_csv(sw + 'paired.tsv', sep='\t').set_index('run') if os.path.exists(sw + 'paired.tsv') else None
    runs = [r for r in S.index if family(r)[0]]
    st = S.loc[runs].copy()
    st.insert(0, 'family', [family(r)[0] for r in runs]); st.insert(1, 'setting', [family(r)[1] for r in runs])
    st['NMI_seed0'] = [nmi.get(r, np.nan) for r in runs]
    st = st.sort_values(['family', 'setting'])
    st.to_csv(out + 'settings.tsv', sep='\t', float_format='%.6g')

    # reproduction of the main evaluation
    M = pd.read_csv(d + 'evaluation/summary.tsv', sep='\t').set_index('run')
    rep = []
    for r in [x for x in runs if x in M.index]:
        cols = [c for c in ACC + ['MoranI_8um'] if c in M.columns]
        dmax = float((S.loc[r, cols].astype(float) - M.loc[r, cols].astype(float)).abs().max())
        same_pg = open(sw + f'per_gene_{r}.tsv', 'rb').read() == open(d + f'evaluation/per_gene_{r}.tsv', 'rb').read()
        rep.append({'run': r, 'summary_columns': len(cols), 'max_abs_difference': dmax, 'per_gene_table_identical': same_pg})
    rep = pd.DataFrame(rep)
    rep.to_csv(out + 'reproduce.tsv', sep='\t', index=False)

    hipt = pd.read_csv(sw + 'per_gene_run_hipt.tsv', sep='\t').set_index('gene')
    best = []
    for f, _, unit in FAM:
        q = st[st.family == f]
        if q.empty:
            continue
        grid = sorted(q.setting)
        for c in ['Pearson_truthpos', 'Pearson_all', 'Spearman_truthpos', 'Spearman_all']:
            r = q[c].idxmax()
            g = pd.read_csv(sw + f'per_gene_{r}.tsv', sep='\t').set_index('gene')[c]
            h = hipt[c].reindex(g.index)
            ok = g.notna() & h.notna()
            nb = int((h[ok] > g[ok]).sum())
            best.append({'family': f, 'metric': c, 'best_setting': f'{unit} {q.at[r, "setting"]:g}', 'run': r,
                         'best_median': q.at[r, c], 'HIPT_median': S.at['run_hipt', c],
                         'HIPT_better_pct': 100 * nb / ok.sum(), 'HIPT_better_n': nb, 'n_genes': int(ok.sum()),
                         'wilcoxon_p': P.at[r, f'wilcoxon_p_{c}'] if P is not None and r in P.index else np.nan,
                         'at_grid_end': 'low end' if q.at[r, 'setting'] == grid[0] else ('high end' if q.at[r, 'setting'] == grid[-1] else '')})
    best = pd.DataFrame(best)
    best.to_csv(out + 'best.tsv', sep='\t', index=False, float_format='%.6g')

    beats = []
    hn = nmi.get('run_hipt', np.nan)
    for r in runs:
        for c in ACC:
            v, h = S.at[r, c], S.at['run_hipt', c]
            if (v > h) if HIGHER(c) else (v < h):
                beats.append({'run': r, 'column': c, 'setting_value': v, 'HIPT_value': h})
        if not np.isnan(st.at[r, 'NMI_seed0']) and not np.isnan(hn) and st.at[r, 'NMI_seed0'] > hn:
            beats.append({'run': r, 'column': 'NMI_seed0', 'setting_value': st.at[r, 'NMI_seed0'], 'HIPT_value': hn})
    pd.DataFrame(beats).to_csv(out + 'beats.tsv', sep='\t', index=False, float_format='%.6g')
    with pd.option_context('display.width', 250, 'display.max_columns', 30, 'display.max_rows', 200):
        print('reproduction:\n', rep.to_string(index=False))
        print('\nbest:\n', best.round(4).to_string(index=False))
        print('\nbeats HIPT:\n', pd.DataFrame(beats).round(4).to_string(index=False) if beats else 'none')
        if (best.at_grid_end != '').any():
            print('\nEXTEND THE GRID:', best[best.at_grid_end != ''][['family', 'metric', 'best_setting', 'at_grid_end']].to_string(index=False))


if __name__ == '__main__':
    main()
