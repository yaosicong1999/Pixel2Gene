#!/usr/bin/env python
"""
Residual stripe in Pixel2Gene predictions (quality-filtering ablation, letter R2#3 / R3#7, Supp. Figs 28-29).

The striped data were made in revision 1 by binomial thinning: every bin kept each count with probability
p_i (0.95 in the high bands, 0.40 in the low bands; extras/hard_stripe_p_i.pickle, one value per bin in the
row order of the revision 1 striped cnts.parquet). Revision 1 recomputed the band of each superpixel column from
stripe_frac/phase; here the band of each superpixel is read from p_i itself, so no geometry has to be guessed.

Per gene and per map (truth = pre-stripe counts, observed = striped input, each run's prediction), over the
superpixels of the domain (mask, exactly one input bin and one truth bin, as evaluation/score_per_gene.py):
    contrast       = (mean_high - mean_low) / (mean_high + mean_low)
    residual       = contrast_map / contrast_observed                        (revision 1 definition)
    residual_excess = (contrast_map - contrast_truth) / (contrast_observed - contrast_truth)
Genes: the top --n_top by total truth counts in the domain (revision 1: top 50 by pre-simulation expression),
restricted to genes every run predicts.

Out: per_gene.tsv (gene x map: contrast, residual, residual_excess), summary.tsv (median and IQR per map),
bands.png (band layout), maps_<gene>.png for --plot_genes (default: the 3 top genes), residual.png.
Figures show residual_excess: the truth itself can differ between bands (tissue is not uniform across them),
and the raw ratio would count that biology as stripe.

  python stripe_bandcontrast.py --input_pref <arm>/preprocess/ --truth_pref <xenium/D>/inputs/ \
      --mask <arm>/preprocess/mask-small-locs_hs.png --p_i <D>/extras/hard_stripe_p_i.pickle \
      --p_i_order <revision 1 striped cnts.parquet> --run filter_p70=<arm>/in_sample/qc_predict_hipt/qc/ \
      --run random_matched_p70=... --out <D>/results/bandcontrast/
"""
import argparse
import os
import pickle
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, 'baselines'))
import common as bc  # noqa: E402


def band_image(input_pref, sp, rows, p_i, p_order, shape):
    """Superpixel image of p_i (nan off the domain); p_i given in the row order of p_order's index."""
    ids = bc.load_locs(input_pref).index.astype(str)
    order = pd.Index(p_order.astype(str))
    if not order.is_unique:
        sys.exit('--p_i_order: ids are not unique')
    pos = order.get_indexer(ids[rows])
    if (pos < 0).any():
        sys.exit(f'{(pos < 0).sum()} input bins have no p_i (ids differ from --p_i_order)')
    img = np.full(shape, np.nan)
    img[sp[:, 0], sp[:, 1]] = p_i[pos]
    return img


def image_from_counts(pref, gene, sp, rows, shape):
    v = pd.read_parquet(pref + 'cnts.parquet', columns=[gene]).to_numpy(np.float64)[:, 0][rows]
    img = np.full(shape, np.nan)
    img[sp[:, 0], sp[:, 1]] = v
    return img


def contrast(img, high, low):
    h, l = np.nanmean(img[high]), np.nanmean(img[low])
    return (h - l) / (h + l) if (h + l) > 0 else np.nan


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--input_pref', required=True, help='striped data prefix (cnts.parquet, locs): the observed map')
    ap.add_argument('--truth_pref', required=True, help='pre-stripe data prefix')
    ap.add_argument('--mask', required=True)
    ap.add_argument('--p_i', required=True)
    ap.add_argument('--p_i_order', required=True, help='parquet whose row index gives the order of --p_i')
    ap.add_argument('--run', action='append', required=True, help='name=<folder with cnts-super/>')
    ap.add_argument('--n_top', type=int, default=50)
    ap.add_argument('--plot_genes', nargs='*', default=None)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = a.out.rstrip('/') + '/'
    os.makedirs(out, exist_ok=True)
    runs = dict(r.split('=', 1) for r in a.run)
    runs = {k: v.rstrip('/') + '/' for k, v in runs.items()}

    mask = bc.load_mask(a.mask)
    sp_in, rows_in = bc.load_bins(a.input_pref, mask)
    sp_tr, rows_tr = bc.load_bins(a.truth_pref, mask)
    dom = np.zeros(mask.shape, bool)
    dom[sp_in[:, 0], sp_in[:, 1]] = True
    tdom = np.zeros(mask.shape, bool)
    tdom[sp_tr[:, 0], sp_tr[:, 1]] = True
    dom &= tdom

    p_i = np.asarray(pickle.load(open(a.p_i, 'rb')), dtype=float)
    p_order = pd.read_parquet(a.p_i_order, columns=[]).index
    if len(p_order) != len(p_i):
        sys.exit(f'--p_i has {len(p_i)} values, --p_i_order {len(p_order)} rows')
    pimg = band_image(a.input_pref, sp_in, rows_in, p_i, p_order, mask.shape)
    levels = np.unique(np.round(pimg[dom], 3))
    if len(levels) != 2:
        sys.exit(f'expected two retention levels in the domain, found {levels}')
    lo, hi = levels
    high, low = dom & np.isclose(pimg, hi, atol=1e-3), dom & np.isclose(pimg, lo, atol=1e-3)
    print(f'domain {int(dom.sum())} superpixels: high band (p={hi}) {int(high.sum())}, low band (p={lo}) {int(low.sum())}',
          flush=True)

    # genes: predicted by every run, top n by truth total in the domain
    pred_genes = set.intersection(*[{f[:-7] for f in os.listdir(p + 'cnts-super') if f.endswith('.pickle')}
                                    for p in runs.values()])
    import pyarrow.parquet as pq
    meta = pq.read_schema(a.truth_pref + 'cnts.parquet')
    idx_cols = set(c for c in (meta.pandas_metadata or {}).get('index_columns', []) if isinstance(c, str))
    truth_genes = [c for c in meta.names if c not in idx_cols and not c.startswith('__')]
    cand = [g for g in truth_genes if g in pred_genes]
    tot = bc.load_counts(a.truth_pref, cand, rows_tr)
    in_dom = dom[sp_tr[:, 0], sp_tr[:, 1]]
    order = np.argsort(-tot[in_dom].sum(0))
    genes = [cand[i] for i in order[:a.n_top]]
    print(f'{len(cand)} genes predicted by every run; scoring the top {len(genes)} by truth counts', flush=True)

    rec = []
    keep = {}
    plot_genes = a.plot_genes if a.plot_genes is not None else genes[:3]
    for g in genes:
        maps = {'truth': image_from_counts(a.truth_pref, g, sp_tr, rows_tr, mask.shape),
                'observed': image_from_counts(a.input_pref, g, sp_in, rows_in, mask.shape)}
        for name, path in runs.items():
            maps[name] = np.where(mask, pickle.load(open(f'{path}cnts-super/{g}.pickle', 'rb')).astype(np.float64), np.nan)
        for k in maps:
            maps[k] = np.where(dom, maps[k], np.nan)
        c = {k: contrast(v, high, low) for k, v in maps.items()}
        for k in maps:
            rec.append({'gene': g, 'map': k, 'contrast': c[k], 'residual': c[k] / c['observed'],
                        'residual_excess': (c[k] - c['truth']) / (c['observed'] - c['truth'])})
        if g in plot_genes:
            keep[g] = maps
    df = pd.DataFrame(rec)
    df.to_csv(out + 'per_gene.tsv', sep='\t', index=False)
    q = lambda s, p: s.quantile(p)
    summ = df.groupby('map', sort=False).agg(
        n_genes=('gene', 'size'), contrast_median=('contrast', 'median'),
        residual_median=('residual', 'median'), residual_q25=('residual', lambda s: q(s, .25)),
        residual_q75=('residual', lambda s: q(s, .75)),
        residual_excess_median=('residual_excess', 'median'),
        residual_excess_q25=('residual_excess', lambda s: q(s, .25)),
        residual_excess_q75=('residual_excess', lambda s: q(s, .75))).reset_index()
    summ.to_csv(out + 'summary.tsv', sep='\t', index=False)
    print(summ.to_string(index=False), flush=True)

    # figures
    ys, xs = np.where(dom)
    crop = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
    plt.figure(figsize=(5, 5))
    plt.imshow(pimg[crop], cmap='coolwarm_r', interpolation='nearest')
    plt.title(f'retention p_i (high {hi}, low {lo})')
    plt.axis('off')
    plt.savefig(out + 'bands.png', dpi=200, bbox_inches='tight')
    plt.close()
    for g, maps in keep.items():
        fig, ax = plt.subplots(1, len(maps), figsize=(3.2 * len(maps), 3.4))
        for axi, (k, v) in zip(ax, maps.items()):
            vv = v[crop]
            axi.imshow(vv, cmap='magma', vmin=0, vmax=np.nanpercentile(vv, 99), interpolation='nearest')
            r = df[(df['gene'] == g) & (df['map'] == k)]['residual_excess'].iloc[0]
            axi.set_title(f'{k}\nresidual stripe {100 * r:.0f}%', fontsize=9)
            axi.axis('off')
        fig.suptitle(g)
        fig.savefig(out + f'maps_{g}.png', dpi=200, bbox_inches='tight')
        plt.close(fig)
    s = summ.set_index('map')
    order = ['truth', 'observed'] + list(runs)
    fig, ax = plt.subplots(figsize=(1.2 * len(order) + 1, 3.5))
    med = 100 * s.loc[order, 'residual_excess_median']
    err = [med - 100 * s.loc[order, 'residual_excess_q25'], 100 * s.loc[order, 'residual_excess_q75'] - med]
    ax.bar(order, med, yerr=err, color=['#999999', '#444444'] + ['C0', 'C1', 'C2', 'C3'][:len(runs)], capsize=3)
    ax.set_ylabel(f'residual stripe above truth, % of observed\n(median and IQR, top {len(genes)} genes)')
    ax.tick_params(axis='x', rotation=30)
    fig.savefig(out + 'residual.png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'done: {out}', flush=True)


if __name__ == '__main__':
    main()
