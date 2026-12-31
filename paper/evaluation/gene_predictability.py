"""Predictability by gene and by expression level (all predicted genes), from the evaluator's per-gene tables.

stats  <dataset> <out>: per-gene quantities that the evaluator does not write, on the evaluation superpixels (labels >= 0 in
       evaluation/nmi/seed0/labels/original.pickle):
       - every gene of the downsampled input: mean count, detection rate (count > 0), rank by mean count (1 = highest),
         whether it is predicted (in run/gene-names.txt) -> input_gene_stats.tsv;
       - every predicted gene, from the truth as evaluation/score_per_gene.py prepares it (clipped to [0, max]; scorings
         truth > 0 and all): SD (ddof 0) of the truth on the evaluator's normalised scale (divided by its sum over the
         scored superpixels), and Moran's I at 8 and 32 um (shared/plot_comparison_downsampled_xenium, NaN outside the
         domain, 32 um = 4 x 4 sum pooling) -> truth_gene_stats.tsv.
report --dataset TAG=<dataset> ... --fig <folder>: reads <dataset>/evaluation_allgenes/per_gene_<run>.tsv (HIPT, downsampled,
       gaussian 8 / 16 um) and the stats; NRMSE = RMSE / truth SD (same scoring, normalised scale). Expression groups:
       thirds of the predicted genes by mean input count (low / medium / high; sorted by mean, ties by name, split as
       evenly as possible), deciles likewise. Writes, per dataset, to <dataset>/evaluation_allgenes/predictability/:
       per_gene.tsv, groups.tsv, associations.tsv, extremes.tsv, coverage.tsv, check.tsv, gene_maps_genes.tsv; and to
       --fig: pearson_vs_expression.{pdf,png}, pearson_vs_moran32.{pdf,png}, pearson_by_decile.{pdf,png}, decile_medians.tsv,
       gene_maps_<TAG>.{pdf,png} (evaluation/plot_gene_maps.py; reference, downsampled, HIPT, gaussian 16 um).
Gene-map rule: in each group, the genes at the 10th, 50th and 90th percentiles of HIPT Pearson (truth > 0) (nearest rank
within the group, ascending); in the low group also the 3 genes with the highest reference Moran's I at 32 um not already
chosen.
"""
import argparse
import math
import os
import pickle
import sys
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in ('baselines', 'shared', '../core'):
    if os.path.join(REPO, _p) not in sys.path:
        sys.path.insert(0, os.path.join(REPO, _p))
sys.path.insert(0, HERE)
import common as bc  # noqa: E402
from norm_sensitivity import setup  # noqa: E402  (evaluation superpixels, truth and input rows)

RUNS = [('run_hipt', 'HIPT'), ('downsampled', 'downsampled'), ('run_gaussian_8um', 'gaussian 8 um'), ('run_gaussian_16um', 'gaussian 16 um')]
SC = ('truthpos', 'all')
G = {}


def init(state):
    G.update(state)


def truth_one(gene):
    from plot_comparison_downsampled_xenium import fast_morans_i_with_nans, pool_matrix
    s = G['s']
    t = pd.read_parquet(s['truth'] + 'cnts.parquet', columns=[gene]).to_numpy(np.float64)[:, 0][s['trows']]
    t = np.clip(t, 0, t.max())
    r = {'gene': gene}
    for sc in SC:
        v = t[t != 0] if sc == 'truthpos' else t
        r[f'ref_sd_norm_{sc}'] = float((v / v.sum()).std()) if len(v) > 1 and v.sum() > 0 else np.nan
    img = np.full(s['mask'].shape, np.nan)
    img[s['tl'][:, 0], s['tl'][:, 1]] = t
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r['ref_moran_8um'] = fast_morans_i_with_nans(img)
        r['ref_moran_32um'] = fast_morans_i_with_nans(pool_matrix(img, 4, method='sum'))
    return r


def do_stats(a):
    d = a.dataset.rstrip('/') + '/'; out = a.out.rstrip('/') + '/'
    os.makedirs(out, exist_ok=True)
    s = setup(d)
    import pyarrow.parquet as pq
    names = [c for c in pq.read_schema(d + 'inputs/cnts.parquet').names if not c.startswith('__index')]
    pred = set(bc.read_lines(d + 'run/gene-names.txt'))
    rows = []
    for c in range(0, len(names), 500):
        x = bc.load_counts(d + 'inputs/', names[c:c + 500], s['drows'])
        rows += [{'gene': g, 'mean_count': float(x[:, j].mean(dtype=np.float64)), 'detection_rate': float((x[:, j] > 0).mean())}
                 for j, g in enumerate(names[c:c + 500])]
    ins = pd.DataFrame(rows)
    ins['rank_mean'] = ins.mean_count.rank(ascending=False, method='min').astype(int)
    ins['predicted'] = ins.gene.isin(pred)
    ins.to_csv(out + 'input_gene_stats.tsv', sep='\t', index=False, float_format='%.8g')
    genes = bc.read_lines(d + 'run/gene-names.txt')
    genes = genes[:a.genes] if a.genes else genes
    with Pool(a.workers, initializer=init, initargs=({'s': s},)) as p:
        tr = pd.DataFrame(p.map(truth_one, genes, chunksize=4))
    tr.to_csv(out + 'truth_gene_stats.tsv', sep='\t', index=False, float_format='%.10g')
    print(f'{d}: {len(s["tl"])} superpixels; {len(ins)} input genes, {int(ins.predicted.sum())} predicted; truth stats for {len(tr)} genes')


def wilcox(x, y):
    dd = (x - y).dropna(); nz = dd[dd != 0]
    return stats.wilcoxon(nz).pvalue if len(nz) else np.nan


def partial_spearman(df, y, x, others):
    r = df[[y, x] + others].dropna().rank()
    if not others:
        return stats.spearmanr(r[y], r[x])
    Z = np.column_stack([np.ones(len(r))] + [r[o].to_numpy() for o in others])
    ry = r[y] - Z @ np.linalg.lstsq(Z, r[y], rcond=None)[0]
    rx = r[x] - Z @ np.linalg.lstsq(Z, r[x], rcond=None)[0]
    rho = np.corrcoef(ry, rx)[0, 1]
    dof = len(r) - 2 - len(others)
    t = rho * np.sqrt(dof / max(1e-300, 1 - rho ** 2))
    return rho, 2 * stats.t.sf(abs(t), dof)


def groups_of(v, n):
    s = v.reset_index().sort_values([v.name, 'gene']).set_index('gene')[v.name]   # by value, ties by gene name
    g = pd.Series(0, index=s.index)
    for k, idx in enumerate(np.array_split(np.arange(len(s)), n)):
        g.iloc[idx] = k + 1
    return g.reindex(v.index)


def do_report(a):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'pdf.fonttype': 42})
    fig_dir = a.fig.rstrip('/') + '/'
    os.makedirs(fig_dir, exist_ok=True)
    allt = {}
    for spec in a.dataset:
        tag, d = spec.split('=', 1); d = d.rstrip('/') + '/'
        name = os.path.basename(d.rstrip('/'))
        ev = (a.allgenes_dir or d + 'evaluation_allgenes/').rstrip('/') + '/'
        st = (a.stats_dir or ev).rstrip('/') + '/'
        out = (a.report_dir.rstrip('/') + f'/{tag}/' if a.report_dir else ev + 'predictability/')
        os.makedirs(out, exist_ok=True)
        pg = {r: pd.read_csv(ev + f'per_gene_{r}.tsv', sep='\t').set_index('gene') for r, _ in RUNS}
        genes = [g for g in bc.read_lines(d + 'run/gene-names.txt') if g in pg['run_hipt'].index]
        ins = pd.read_csv(st + 'input_gene_stats.tsv', sep='\t').set_index('gene')
        tr = pd.read_csv(st + 'truth_gene_stats.tsv', sep='\t').set_index('gene')
        genes = [g for g in genes if g in tr.index]
        t = pd.DataFrame(index=pd.Index(genes, name='gene'))
        t['mean_count'] = ins.loc[genes, 'mean_count']; t['log10_mean_count'] = np.log10(t.mean_count)
        t['detection_rate'] = ins.loc[genes, 'detection_rate']; t['rank_mean_input'] = ins.loc[genes, 'rank_mean']
        t['ref_moran_8um'] = tr.loc[genes, 'ref_moran_8um']; t['ref_moran_32um'] = tr.loc[genes, 'ref_moran_32um']
        for r, lab in RUNS:
            for sc in SC:
                t[f'Pearson_{sc}_{r}'] = pg[r].loc[genes, f'Pearson_{sc}']
                t[f'Spearman_{sc}_{r}'] = pg[r].loc[genes, f'Spearman_{sc}']
                t[f'NRMSE_{sc}_{r}'] = pg[r].loc[genes, f'RMSE_{sc}'] / tr.loc[genes, f'ref_sd_norm_{sc}']
        for sc in SC:
            t[f'Pearson_{sc}_best_gaussian'] = t[[f'Pearson_{sc}_run_gaussian_8um', f'Pearson_{sc}_run_gaussian_16um']].max(1)
        t['group'] = groups_of(t.mean_count, 3).map({1: 'low', 2: 'medium', 3: 'high'})
        t['decile'] = groups_of(t.mean_count, 10)
        t.to_csv(out + 'per_gene.tsv', sep='\t', float_format='%.6g')
        # check against the main evaluation on its genes
        main = pd.read_csv(d + 'evaluation/per_gene_run_hipt.tsv', sep='\t').set_index('gene')
        common = [g for g in main.index if g in pg['run_hipt'].index]
        cols = [c for c in main.columns if c in pg['run_hipt'].columns]
        diff = (pg['run_hipt'].loc[common, cols] - main.loc[common, cols]).abs().max().max()
        pd.DataFrame([{'evaluation_genes_compared': len(common), 'columns': len(cols), 'max_abs_difference': diff}]
                     ).to_csv(out + 'check.tsv', sep='\t', index=False)
        # coverage
        notp = ins[~ins.predicted]
        pd.DataFrame([{'predicted_genes': len(t), 'mean_count_min': t.mean_count.min(), 'mean_count_max': t.mean_count.max(),
                       'detection_min': t.detection_rate.min(), 'detection_max': t.detection_rate.max(), 'input_genes': len(ins),
                       'not_predicted': len(notp), 'not_predicted_detected_ge_1pct': int((notp.detection_rate >= 0.01).sum()),
                       'not_predicted_detected_ge_5pct': int((notp.detection_rate >= 0.05).sum())}]
                     ).to_csv(out + 'coverage.tsv', sep='\t', index=False, float_format='%.6g')
        # groups
        rows = []
        for gname in ['high', 'medium', 'low']:
            q = t[t.group == gname]
            r = {'group': gname, 'n': len(q), 'mean_count_min': q.mean_count.min(), 'mean_count_max': q.mean_count.max(),
                 'median_detection': q.detection_rate.median()}
            for run, lab in RUNS:
                for sc in SC:
                    for m in ('Pearson', 'Spearman', 'NRMSE'):
                        r[f'{m}_{sc}_{run}'] = q[f'{m}_{sc}_{run}'].median()
            for m in ('Pearson', 'Spearman'):
                for sc in SC:
                    h = q[f'{m}_{sc}_run_hipt']
                    for oth, col in [('downsampled', q[f'{m}_{sc}_downsampled']),
                                     ('best_gaussian', q[[f'{m}_{sc}_run_gaussian_8um', f'{m}_{sc}_run_gaussian_16um']].max(1))]:
                        ok = h.notna() & col.notna()
                        r[f'HIPT_beats_{oth}_{m}_{sc}_pct'] = 100 * float((h[ok] > col[ok]).mean())
                        r[f'HIPT_beats_{oth}_{m}_{sc}_n'] = int((h[ok] > col[ok]).sum())
                        r[f'HIPT_vs_{oth}_{m}_{sc}_wilcoxon_p'] = wilcox(h[ok], col[ok])
            rows.append(r)
        pd.DataFrame(rows).to_csv(out + 'groups.tsv', sep='\t', index=False, float_format='%.6g')
        # associations
        y = 'Pearson_truthpos_run_hipt'
        xs = ['log10_mean_count', 'detection_rate', 'ref_moran_32um']
        rows = []
        for x in xs:
            rho, p = stats.spearmanr(t[x], t[y], nan_policy='omit')
            prho, pp = partial_spearman(t, y, x, [o for o in xs if o != x])
            rows.append({'x': x, 'spearman_rho': rho, 'p': p, 'partial_rho_given_other_two': prho, 'partial_p': pp, 'n': int(t[[x, y]].dropna().shape[0])})
        pd.DataFrame(rows).to_csv(out + 'associations.tsv', sep='\t', index=False, float_format='%.6g')
        # extremes
        srt = t.sort_values(y, ascending=False)
        ext = pd.concat([srt.head(20).assign(extreme='top 20'), srt.tail(20).assign(extreme='bottom 20')])
        ext.to_csv(out + 'extremes.tsv', sep='\t', float_format='%.6g')
        # gene-map picks (rule fixed in the docstring)
        picks = []
        for gname in ['high', 'medium', 'low']:
            q = t[t.group == gname][y].dropna().reset_index().sort_values([y, 'gene']).reset_index(drop=True)
            for pct in (90, 50, 10):
                i = max(0, math.ceil(pct / 100 * len(q)) - 1)
                picks.append((q.at[i, 'gene'], f'{gname} P{pct}'))
        taken = {g for g, _ in picks}
        low = t[t.group == 'low'].sort_values(['ref_moran_32um'], ascending=False)
        for g in [g for g in low.index if g not in taken][:3]:
            picks.append((g, f'low, Moran32 top'))
        gm = pd.DataFrame([{'dataset': tag, 'rule': 'gene_predictability', 'label': lab, 'gene': g,
                            **{f'Pearson_truthpos_{r}': t.at[g, f'Pearson_truthpos_{r}'] for r in ('downsampled', 'run_hipt', 'run_gaussian_16um')},
                            **{f'Pearson_all_{r}': t.at[g, f'Pearson_all_{r}'] for r in ('downsampled', 'run_hipt', 'run_gaussian_16um')}}
                           for g, lab in picks])
        gm.to_csv(out + 'gene_maps_genes.tsv', sep='\t', index=False, float_format='%.6g')
        allt[tag] = (name, d, t, gm)

    # figures
    ds = list(allt.items())
    for x, xl, fn in [('log10_mean_count', 'log10 mean count per superpixel, downsampled input', 'pearson_vs_expression'),
                      ('ref_moran_32um', "reference Moran's I at 32 µm", 'pearson_vs_moran32')]:
        fig, axes = plt.subplots(1, len(ds), figsize=(5 * len(ds), 4.2), sharey=True, squeeze=False)
        for ax, (tag, (name, d, t, gm)) in zip(axes[0], ds):
            ax.scatter(t[x], t['Pearson_truthpos_downsampled'], s=4, color='#f47230', alpha=0.5, edgecolor='none', label='downsampled input')
            ax.scatter(t[x], t['Pearson_truthpos_run_hipt'], s=4, color='#257de0', alpha=0.6, edgecolor='none', label='Pixel2Gene (HIPT)')
            ax.set_xlabel(xl); ax.set_title(f'{name} ({len(t)} genes)', fontsize=9)
            ax.spines[['top', 'right']].set_visible(False)
        axes[0, 0].set_ylabel('Pearson (ref > 0)'); axes[0, 0].legend(frameon=False, markerscale=3)
        fig.tight_layout()
        for ext in ('pdf', 'png'):
            fig.savefig(fig_dir + f'{fn}.{ext}', dpi=200, facecolor='white')
        plt.close(fig)
    fig, axes = plt.subplots(1, len(ds), figsize=(5 * len(ds), 4.0), sharey=True, squeeze=False)
    dm = []
    for ax, (tag, (name, d, t, gm)) in zip(axes[0], ds):
        g = t.groupby('decile')
        q = pd.DataFrame({'mean_count_median': g.mean_count.median(), 'HIPT': g['Pearson_truthpos_run_hipt'].median(),
                          'downsampled': g['Pearson_truthpos_downsampled'].median(),
                          'best gaussian (8 or 16 µm, per gene)': g['Pearson_truthpos_best_gaussian'].median(), 'n': g.size()})
        for col, c in [('HIPT', '#257de0'), ('downsampled', '#f47230'), ('best gaussian (8 or 16 µm, per gene)', '#00b894')]:
            ax.plot(q.index, q[col], marker='o', ms=4, lw=2, color=c, label=col)
        ax.set_xticks(range(1, 11)); ax.set_xlabel('expression decile (1 = lowest mean input count)')
        ax.set_title(name, fontsize=9); ax.spines[['top', 'right']].set_visible(False)
        dm.append(q.reset_index().assign(dataset=name))
    axes[0, 0].set_ylabel('median Pearson (ref > 0)'); axes[0, 0].legend(frameon=False)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(fig_dir + f'pearson_by_decile.{ext}', dpi=200, facecolor='white')
    plt.close(fig)
    pd.concat(dm).to_csv(fig_dir + 'decile_medians.tsv', sep='\t', index=False, float_format='%.6g')
    # gene maps
    import plot_gene_maps as pgm
    cols = [c for c in pgm.COLS if c[0] in ('original', 'downsampled', 'run_hipt', 'run_gaussian_16um')]
    for tag, (name, d, t, gm) in ds:
        pgm.plot(tag, pgm.paths(d), gm.reset_index(drop=True), fig_dir, 200, cols=cols)
    print('report written for', [n for n, *_ in allt.values()])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', choices=['stats', 'report'])
    ap.add_argument('dataset', nargs='?')
    ap.add_argument('out', nargs='?')
    ap.add_argument('--genes', type=int, default=0, help='stats, test: only the first N predicted genes')
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--dataset', dest='datasets', action='append', default=[], help='report: TAG=<dataset folder>')
    ap.add_argument('--fig', default=None)
    ap.add_argument('--allgenes_dir', default=None, help='report, test: per-gene tables folder instead of <dataset>/evaluation_allgenes/')
    ap.add_argument('--stats_dir', default=None, help='report, test: folder of the stats step output')
    ap.add_argument('--report_dir', default=None, help='report, test: write the tables to <report_dir>/<TAG>/ instead')
    a = ap.parse_args()
    if a.step == 'stats':
        do_stats(a)
    else:
        a.dataset = a.datasets
        do_report(a)


if __name__ == '__main__':
    main()
