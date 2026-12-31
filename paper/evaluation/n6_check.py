"""What N6 (per-superpixel library size, then log1p) of evaluation/norm_sensitivity.py measures; no new predictions.

Library size L of a map at a superpixel = sum over the evaluation genes of its values clipped to [0, max of the truth of
that gene], exactly as norm_sensitivity.py; N6 value = log1p(x * median(L) / L) (0 where L = 0). Superpixels: the
evaluation domain. Per gene (evaluation genes):
  1. on the truth > 0 superpixels, the shares of truth counts equal to 1, equal to 2 and >= 3 (median over genes, and
     pooled over genes);
  2. Pearson and Spearman between the N6-normalised truth and 1 / L_truth, over truth > 0 and over all superpixels with
     L_truth > 0 (median over genes);
and per map (the 13 methods of norm_sensitivity.py): Pearson between its L and L_truth over the domain (NA if L is
constant), next to its N6 median Pearson (truth > 0) and rank from <norm>/ranks.tsv.
usage: python paper/evaluation/n6_check.py <dataset folder> <out folder> [--norm <evaluation_norm folder>] [--genes N] [--workers W]
Writes count_shares.tsv, n6_vs_inverse_library.tsv (per gene), library_size_corr.tsv, summary.tsv, params.json.
"""
import argparse
import json
import os
import sys
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import norm_sensitivity as ns  # noqa: E402  (setup, values, truth_values, totals_one: the N6 definition)

G = ns.G


def gene_work(gene):
    t = ns.truth_values(gene); t = np.clip(t, 0, t.max())
    Lt = G['L']['truth']; f = np.where(Lt > 0, np.median(Lt) / np.where(Lt > 0, Lt, 1), 0.0)
    n6 = np.log1p(t * f)
    pos = t > 0
    c = t[pos]
    r = {'gene': gene, 'n_truthpos': int(pos.sum()), 'n1': int((c == 1).sum()), 'n2': int((c == 2).sum()), 'n3plus': int((c >= 3).sum())}
    inv = np.where(Lt > 0, 1.0 / np.where(Lt > 0, Lt, 1), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for sc, sel in (('truthpos', pos & (Lt > 0)), ('all', Lt > 0)):
            r[f'pearson_n6ref_invL_{sc}'] = stats.pearsonr(n6[sel], inv[sel])[0] if sel.sum() > 2 else np.nan
            r[f'spearman_n6ref_invL_{sc}'] = stats.spearmanr(n6[sel], inv[sel])[0] if sel.sum() > 2 else np.nan
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dataset'); ap.add_argument('out')
    ap.add_argument('--norm', default=None, help='evaluation_norm folder (default <dataset>/evaluation_norm/)')
    ap.add_argument('--genes', type=int, default=0, help='test: per-gene parts on the first N evaluation genes only')
    ap.add_argument('--workers', type=int, default=16)
    a = ap.parse_args()
    d = a.dataset.rstrip('/') + '/'; out = a.out.rstrip('/') + '/'
    nd = (a.norm or d + 'evaluation_norm/').rstrip('/') + '/'
    os.makedirs(out, exist_ok=True)
    genes = [l.strip() for l in open(d + 'evaluation/eval-gene-names.txt') if l.strip()]
    s = ns.setup(d)
    labs = ['truth'] + [m[0] for m in s['models']]
    with Pool(a.workers, initializer=ns.init, initargs=({'s': s},)) as p:   # library sizes, as norm_sensitivity.py
        L = {k: np.zeros(len(s['tl'])) for k in labs}
        for r in p.imap_unordered(ns.totals_one, genes, chunksize=4):
            for k in labs:
                L[k] += r[k]
    gsel = genes[:a.genes] if a.genes else genes
    with Pool(a.workers, initializer=ns.init, initargs=({'s': s, 'L': L},)) as p:
        g = pd.DataFrame(p.map(gene_work, gsel, chunksize=4))
    for k in ('n1', 'n2', 'n3plus'):
        g[f'share_{k}'] = g[k] / g.n_truthpos
    g.to_csv(out + 'count_shares.tsv', sep='\t', index=False, columns=['gene', 'n_truthpos', 'n1', 'n2', 'n3plus', 'share_n1', 'share_n2', 'share_n3plus'], float_format='%.6g')
    g.to_csv(out + 'n6_vs_inverse_library.tsv', sep='\t', index=False, float_format='%.6g',
             columns=['gene'] + [c for c in g.columns if c.startswith(('pearson_', 'spearman_'))])
    rk = pd.read_csv(nd + 'ranks.tsv', sep='\t')
    rk = rk[(rk.norm == 'N6') & (rk.scoring == 'truthpos')].set_index('model')
    rows = []
    for k in labs[1:]:
        x, y = L[k], L['truth']
        r = stats.pearsonr(x, y)[0] if np.ptp(x) > 0 else np.nan
        rows.append({'model': k, 'pearson_L_vs_L_truth': r, 'L_constant': bool(np.ptp(x) == 0), 'median_L': float(np.median(x)),
                     'N6_median_Pearson_truthpos': rk.at[k, 'Pearson'] if k in rk.index else np.nan,
                     'N6_rank_Pearson_truthpos': rk.at[k, 'Pearson_rank'] if k in rk.index else np.nan})
    lc = pd.DataFrame(rows)
    lc.to_csv(out + 'library_size_corr.tsv', sep='\t', index=False, float_format='%.6g')
    tot = g[['n_truthpos', 'n1', 'n2', 'n3plus']].sum()
    summ = {'genes': len(g), 'superpixels': int(len(s['tl'])), 'superpixels_L_truth_0': int((L['truth'] == 0).sum()),
            'median_share_1': g.share_n1.median(), 'median_share_2': g.share_n2.median(), 'median_share_3plus': g.share_n3plus.median(),
            'pooled_share_1': tot.n1 / tot.n_truthpos, 'pooled_share_2': tot.n2 / tot.n_truthpos, 'pooled_share_3plus': tot.n3plus / tot.n_truthpos}
    for c in [c for c in g.columns if c.startswith(('pearson_', 'spearman_'))]:
        summ[f'median_{c}'] = g[c].median()
    pd.DataFrame([summ]).to_csv(out + 'summary.tsv', sep='\t', index=False, float_format='%.6g')
    json.dump({'dataset': d, 'norm_folder': nd, 'genes': len(g), 'library_size': 'sum over the evaluation genes of clipped values (norm_sensitivity.py)',
               'code': ns.bc.code_info([os.path.abspath(__file__), os.path.join(HERE, 'norm_sensitivity.py')])}, open(out + 'params.json', 'w'), indent=1)
    print(pd.DataFrame([summ]).T.to_string()); print(lc.to_string(index=False))


if __name__ == '__main__':
    main()
