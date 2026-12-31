"""How much of each gene's predictability is shared depth (all predicted genes); no new predictions.

compute <dataset> <out>: on the evaluation superpixels, per predicted gene g (run/gene-names.txt), both scorings (truth > 0, all):
  r_HIPT        HIPT's Pearson with the truth, read from <dataset>/evaluation_allgenes/per_gene_run_hipt.tsv
  r_depth_pred  Pearson between the truth of g and T_pred,-g = sum of HIPT's predictions (raw values) over all predicted
                genes except g
  r_depth_ref   Pearson between the truth of g and T_ref,-g = the truth's total over all genes of its cnts.parquet except g
  partial_r     partial Pearson between HIPT's prediction for g and the truth of g, given T_pred,-g (both residualised on
                T_pred,-g with an intercept, over the scored superpixels)
  As evaluation/score_per_gene.py, the truth and the prediction of g are clipped to [0, max of the truth of g] (Pearson is
  scale-free, so its sum normalisation does not matter); the depth maps are not clipped.
  Writes <out>per_gene_depth.tsv and <out>totals.npz.
report --dataset TAG=<dataset> ... --fig <folder>: medians overall and by expression third (Task 5 groups, read from
  <dataset>/evaluation_allgenes/predictability/per_gene.tsv), r_HIPT vs r_depth_pred (% genes, Wilcoxon P, Spearman rho),
  the Task 5 extremes with the four values and the rank by partial r (truth > 0), new extremes by partial r (truth > 0), and
  associations of partial r (truth > 0) with log mean count, detection rate, reference Moran's I at 32 um (Spearman rho,
  partial rho given the other two). Tables to <dataset>/evaluation_depth_only/report/, figure r_hipt_vs_depth.{png,pdf}
  to --fig.
"""
import argparse
import os
import pickle
import sys
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import norm_sensitivity as ns  # noqa: E402  (setup: evaluation superpixels, truth and input rows)

G = {}
SC = ('truthpos', 'all')


def init(state):
    G.update(state)


def pred_values(gene):
    s = G['s']
    img = pickle.load(open(f"{G['hipt']}cnts-super/{gene}.pickle", 'rb')).astype(np.float64)
    x = img[s['tl'][:, 0], s['tl'][:, 1]]
    assert not np.isnan(x).any()
    return x


def sum_preds(genes):
    tot = None
    for g in genes:
        x = pred_values(g)
        tot = x if tot is None else tot + x
    return tot


def partial(x, y, z):
    Z = np.column_stack([np.ones(len(z)), z])
    rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
    ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    if np.ptp(rx) == 0 or np.ptp(ry) == 0:
        return np.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def gene_work(gene):
    s = G['s']
    t = pd.read_parquet(s['truth'] + 'cnts.parquet', columns=[gene]).to_numpy(np.float64)[:, 0][s['trows']]
    p = pred_values(gene)
    Tp = G['Tpred'] - p
    Tr = G['Tref'] - t
    thr = t.max()
    tc, pc = np.clip(t, 0, thr), np.clip(p, 0, thr)
    r = {'gene': gene}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for sc in SC:
            sel = tc != 0 if sc == 'truthpos' else np.ones(len(tc), bool)
            if sel.sum() < 3:
                r.update({f'r_depth_pred_{sc}': np.nan, f'r_depth_ref_{sc}': np.nan, f'partial_r_{sc}': np.nan}); continue
            r[f'r_depth_pred_{sc}'] = stats.pearsonr(tc[sel], Tp[sel])[0] if np.ptp(Tp[sel]) > 0 else np.nan
            r[f'r_depth_ref_{sc}'] = stats.pearsonr(tc[sel], Tr[sel])[0] if np.ptp(Tr[sel]) > 0 else np.nan
            r[f'partial_r_{sc}'] = partial(pc[sel], tc[sel], Tp[sel])
            r[f'n_{sc}'] = int(sel.sum())
    return r


def compute(a):
    d = a.dataset.rstrip('/') + '/'; out = a.out.rstrip('/') + '/'
    os.makedirs(out, exist_ok=True)
    s = ns.setup(d)
    genes = [l.strip() for l in open(d + 'run/gene-names.txt') if l.strip()]
    hipt = d + 'run/qc_predict_hipt/qc/'
    init({'s': s, 'hipt': hipt})
    chunks = [genes[i::a.workers] for i in range(a.workers)]
    with Pool(a.workers, initializer=init, initargs=({'s': s, 'hipt': hipt},)) as p:
        Tpred = sum(p.map(sum_preds, chunks))
    import pyarrow.parquet as pq
    names = [c for c in pq.read_schema(s['truth'] + 'cnts.parquet').names if not c.startswith('__index')]
    Tref = np.zeros(len(s['tl']))
    for c in range(0, len(names), 500):
        Tref += pd.read_parquet(s['truth'] + 'cnts.parquet', columns=names[c:c + 500]).to_numpy(np.float64)[s['trows']].sum(1)
    np.savez(out + 'totals.npz', T_pred=Tpred, T_ref=Tref)
    gsel = genes[:a.genes] if a.genes else genes
    with Pool(a.workers, initializer=init, initargs=({'s': s, 'hipt': hipt, 'Tpred': Tpred, 'Tref': Tref},)) as p:
        df = pd.DataFrame(p.map(gene_work, gsel, chunksize=4))
    pg = pd.read_csv(d + 'evaluation_allgenes/per_gene_run_hipt.tsv', sep='\t').set_index('gene')
    for sc in SC:
        df.insert(1, f'r_HIPT_{sc}', pg.loc[df.gene, f'Pearson_{sc}'].to_numpy())
    df.to_csv(out + 'per_gene_depth.tsv', sep='\t', index=False, float_format='%.6g')
    print(f'{d}: {len(df)} genes; reference genes in T_ref: {len(names)}; superpixels {len(s["tl"])}')
    print(df.describe().T.to_string())


def report(a):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from gene_predictability import partial_spearman
    plt.rcParams.update({'font.size': 8, 'pdf.fonttype': 42})
    fig_dir = a.fig.rstrip('/') + '/'; os.makedirs(fig_dir, exist_ok=True)
    panels = []
    for spec in a.datasets:
        tag, d = spec.split('=', 1); d = d.rstrip('/') + '/'
        name = os.path.basename(d.rstrip('/'))
        src = (a.depth_dir.rstrip('/') + f'/{tag}/' if a.depth_dir else d + 'evaluation_depth_only/')
        out = src + 'report/'; os.makedirs(out, exist_ok=True)
        dp = pd.read_csv(src + 'per_gene_depth.tsv', sep='\t').set_index('gene')
        t5 = pd.read_csv(d + 'evaluation_allgenes/predictability/per_gene.tsv', sep='\t').set_index('gene')
        dp = dp.join(t5[['group', 'mean_count', 'log10_mean_count', 'detection_rate', 'rank_mean_input', 'ref_moran_8um', 'ref_moran_32um']], how='left')
        dp['rank_partial_r_truthpos'] = dp.partial_r_truthpos.rank(ascending=False, method='min')
        vals = [f'{v}_{sc}' for v in ('r_HIPT', 'r_depth_pred', 'r_depth_ref', 'partial_r') for sc in SC]
        med = [{'group': 'all', 'n': len(dp), **dp[vals].median().to_dict()}]
        for gname in ('high', 'medium', 'low'):
            q = dp[dp.group == gname]
            med.append({'group': gname, 'n': len(q), **q[vals].median().to_dict()})
        pd.DataFrame(med).to_csv(out + 'medians.tsv', sep='\t', index=False, float_format='%.6g')
        cmp_ = []
        for sc in SC:
            for gname in ('all', 'high', 'medium', 'low'):
                q = dp if gname == 'all' else dp[dp.group == gname]
                ok = q[f'r_HIPT_{sc}'].notna() & q[f'r_depth_pred_{sc}'].notna()
                x, y = q.loc[ok, f'r_HIPT_{sc}'], q.loc[ok, f'r_depth_pred_{sc}']
                dd = (x - y); nz = dd[dd != 0]
                cmp_.append({'scoring': sc, 'group': gname, 'n': int(ok.sum()), 'n_r_HIPT_gt_depth': int((x > y).sum()),
                             'pct_r_HIPT_gt_depth': 100 * float((x > y).mean()), 'wilcoxon_p': stats.wilcoxon(nz).pvalue if len(nz) else np.nan,
                             'spearman_rho_r_HIPT_vs_depth': stats.spearmanr(x, y)[0], 'spearman_p': stats.spearmanr(x, y)[1]})
        pd.DataFrame(cmp_).to_csv(out + 'hipt_vs_depth.tsv', sep='\t', index=False, float_format='%.6g')
        ext5 = pd.read_csv(d + 'evaluation_allgenes/predictability/extremes.tsv', sep='\t')[['gene', 'extreme']]
        cur = ext5.join(dp[vals + ['rank_partial_r_truthpos', 'group']], on='gene')
        cur.to_csv(out + 'task5_extremes_depth.tsv', sep='\t', index=False, float_format='%.6g')
        srt = dp.sort_values('partial_r_truthpos', ascending=False)
        cols = ['group', 'mean_count', 'detection_rate', 'rank_mean_input', 'ref_moran_8um', 'ref_moran_32um'] + vals + ['rank_partial_r_truthpos']
        new = pd.concat([srt.head(20).assign(extreme='top 20 by partial r'), srt.tail(20).assign(extreme='bottom 20 by partial r')])
        new[['extreme'] + cols].to_csv(out + 'partial_r_extremes.tsv', sep='\t', float_format='%.6g')
        y = 'partial_r_truthpos'; xs = ['log10_mean_count', 'detection_rate', 'ref_moran_32um']
        asc = []
        for x in xs:
            rho, p = stats.spearmanr(dp[x], dp[y], nan_policy='omit')
            prho, pp = partial_spearman(dp, y, x, [o for o in xs if o != x])
            asc.append({'x': x, 'spearman_rho': rho, 'p': p, 'partial_rho_given_other_two': prho, 'partial_p': pp, 'n': int(dp[[x, y]].dropna().shape[0])})
        pd.DataFrame(asc).to_csv(out + 'associations.tsv', sep='\t', index=False, float_format='%.6g')
        panels.append((name, dp))
        print(name); print(pd.DataFrame(med).round(3).to_string(index=False)); print(pd.DataFrame(cmp_).to_string(index=False)); print(pd.DataFrame(asc).to_string(index=False))
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4.6), squeeze=False)
    colours = {'high': '#257de0', 'medium': '#00b894', 'low': '#f47230'}
    for ax, (name, dp) in zip(axes[0], panels):
        for gname in ('high', 'medium', 'low'):
            q = dp[dp.group == gname]
            ax.scatter(q.r_depth_pred_truthpos, q.r_HIPT_truthpos, s=4, alpha=0.5, color=colours[gname], edgecolor='none', label=f'{gname} expression')
        lo = np.nanmin([dp.r_depth_pred_truthpos.min(), dp.r_HIPT_truthpos.min()]); hi = np.nanmax([dp.r_depth_pred_truthpos.max(), dp.r_HIPT_truthpos.max()])
        ax.plot([lo, hi], [lo, hi], '--', color='#555555', lw=1, label='1:1')
        ax.set_xlabel('r_depth_pred (ref > 0): truth vs sum of the other HIPT predictions'); ax.set_ylabel('r_HIPT (ref > 0)')
        ax.set_title(f'{name} ({len(dp)} genes)', fontsize=9); ax.spines[['top', 'right']].set_visible(False)
    axes[0, 0].legend(frameon=False, markerscale=3)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(fig_dir + f'r_hipt_vs_depth.{ext}', dpi=200, facecolor='white')
    pd.concat([dp.assign(dataset=n) for n, dp in panels]).to_csv(fig_dir + 'r_hipt_vs_depth.tsv', sep='\t', float_format='%.6g')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', choices=['compute', 'report'])
    ap.add_argument('dataset', nargs='?'); ap.add_argument('out', nargs='?')
    ap.add_argument('--genes', type=int, default=0, help='compute, test: only the first N predicted genes')
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--dataset', dest='datasets', action='append', default=[], help='report: TAG=<dataset folder>')
    ap.add_argument('--fig', default=None)
    ap.add_argument('--depth_dir', default=None, help='report, test: folder holding <TAG>/per_gene_depth.tsv instead of <dataset>/evaluation_depth_only/')
    a = ap.parse_args()
    compute(a) if a.step == 'compute' else report(a)


if __name__ == '__main__':
    main()
