"""HIPT's gain over light smoothing against gene expression, from the evaluation outputs (no new scores).

Per dataset (--dataset TAG=<dataset folder>, the layout of evaluation/plot_gene_maps.py), for every evaluation gene:
  x = the gene's mean count per superpixel in the downsampled input (inputs/), over the evaluation domain
      (labels >= 0 in evaluation/nmi/seed0/labels/original.pickle);
  y = HIPT's Pearson (truth > 0) minus the higher of gaussian 8 um and gaussian 16 um, all read from the evaluation's
      per_gene_*.tsv.
Bins: 10 equal-count bins of x (genes sorted by x, ties by name, split as evenly as possible).
Writes to --out: gain_vs_expression.{pdf,png} (one panel per dataset; the genes of --genes highlighted), gain_bins.tsv;
prints the Spearman correlation of x and y per dataset.
usage: python paper/evaluation/plot_gain_vs_expression.py --dataset crc=<N> --dataset mb=<MB> --genes <gene_maps/genes.tsv> --out <OUT>
"""
import argparse
import os
import pickle
import sys

import numpy as np
import pandas as pd
from scipy import stats

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, 'baselines'))
import common as bc  # noqa: E402

N_BINS = 10
POINT, ACCENT, LINE, INK, INK2 = '#b5b5b5', '#ec4647', '#257de0', '#1a1a1a', '#555555'


def gene_table(d):
    d = d.rstrip('/') + '/'
    ev = d + 'evaluation/'
    genes = bc.read_lines(ev + 'eval-gene-names.txt')
    lab = np.asarray(pickle.load(open(ev + 'nmi/seed0/labels/original.pickle', 'rb')))
    dom = lab >= 0
    mask = bc.load_mask(d + 'run/mask-small-locs_hs.png')
    locs, rows = bc.load_bins(d + 'inputs/', mask)
    keep = dom[locs[:, 0], locs[:, 1]]
    assert keep.sum() == dom.sum(), 'every domain superpixel must hold one input bin'
    x = bc.load_counts(d + 'inputs/', genes, rows[keep]).mean(0, dtype=np.float64)
    pg = {r: pd.read_csv(ev + f'per_gene_{r}.tsv', sep='\t').set_index('gene').loc[genes, 'Pearson_truthpos']
          for r in ('run_hipt', 'run_gaussian_8um', 'run_gaussian_16um')}
    best = np.maximum(pg['run_gaussian_8um'].to_numpy(), pg['run_gaussian_16um'].to_numpy())
    t = pd.DataFrame({'gene': genes, 'x_mean_count': x, 'pearson_hipt': pg['run_hipt'].to_numpy(),
                      'pearson_best_gaussian': best})
    t['y_gain'] = t.pearson_hipt - t.pearson_best_gaussian
    return t, int(dom.sum())


def bins(t):
    t = t.sort_values(['x_mean_count', 'gene']).reset_index(drop=True)
    t['bin'] = 0
    for b, idx in enumerate(np.array_split(np.arange(len(t)), N_BINS)):
        t.loc[idx, 'bin'] = b + 1
    g = t.groupby('bin')
    return t, pd.DataFrame({'x_min': g.x_mean_count.min(), 'x_max': g.x_mean_count.max(), 'x_median': g.x_mean_count.median(),
                            'n_genes': g.size(), 'median_y': g.y_gain.median(),
                            'pct_y_gt_0': 100 * g.y_gain.apply(lambda v: (v > 0).mean())}).reset_index()


def place_labels(fig, ax, t, b, hi):
    """Label each highlighted gene where its text box overlaps no other label, no highlighted point, no median-line
    marker or segment, not the legend, and stays inside the axes; among such places, the one covering the fewest grey
    points, then the closest. Candidates: 16 directions x 8 distances (points); a thin leader line beyond the nearest
    ring. Greedy, genes in order of x. Works in display units after the final layout, so it holds at any save dpi."""
    r_ = fig.canvas.get_renderer()
    px = fig.dpi / 72.0                                  # display pixels per point
    tr = ax.transData.transform
    grey = tr(np.column_stack([t.x_mean_count, t.y_gain]))
    hl = tr(np.column_stack([hi.x_mean_count, hi.y_gain]))
    bp = tr(np.column_stack([b.x_median, b.median_y]))
    line = np.vstack([np.linspace(bp[i], bp[i + 1], 25) for i in range(len(bp) - 1)]) if len(bp) > 1 else bp
    box_ax = ax.get_window_extent(r_)
    leg = ax.get_legend()
    box_leg = leg.get_window_extent(r_) if leg is not None else None
    placed = []
    pad = 1.5 * px

    def inside(pts, bb, rad):
        return ((pts[:, 0] > bb.x0 - rad) & (pts[:, 0] < bb.x1 + rad) & (pts[:, 1] > bb.y0 - rad) & (pts[:, 1] < bb.y1 + rad))

    def hit(bb, o):
        return bb.x0 < o.x1 and o.x0 < bb.x1 and bb.y0 < o.y1 and o.y0 < bb.y1

    for i, r in enumerate(hi.sort_values('x_mean_count').itertuples()):
        me = tr([[r.x_mean_count, r.y_gain]])[0]
        others = hl[~np.all(np.isclose(hl, me), axis=1)]
        best = None
        for dist in (6, 10, 16, 24, 34, 46, 60, 76):
            for ang in np.arange(0, 360, 22.5):
                dx, dy = dist * np.cos(np.radians(ang)), dist * np.sin(np.radians(ang))
                ha = 'left' if dx > 1 else ('right' if dx < -1 else 'center')
                va = 'bottom' if dy > 1 else ('top' if dy < -1 else 'center')
                ann = ax.annotate(r.gene, (r.x_mean_count, r.y_gain), xytext=(dx, dy), textcoords='offset points',
                                  ha=ha, va=va, fontsize=7, color=INK, zorder=6)
                bb = ann.get_window_extent(r_)   # no arrow yet: the text box
                bb = type(bb).from_extents(bb.x0 - pad, bb.y0 - pad, bb.x1 + pad, bb.y1 + pad)
                ann.remove()
                bad = (any(hit(bb, o) for o in placed) or inside(others, bb, 2.7 * px).any() or inside(me[None], bb, 2.7 * px).any()
                       or inside(bp, bb, 2.0 * px).any() or inside(line, bb, 0.8 * px).any()
                       or (box_leg is not None and hit(bb, box_leg))
                       or bb.x0 < box_ax.x0 or bb.x1 > box_ax.x1 or bb.y0 < box_ax.y0 or bb.y1 > box_ax.y1)
                score = (1e6 if bad else 0) + 100 * int(inside(grey, bb, 1.6 * px).sum()) + dist
                if best is None or score < best[0]:
                    best = (score, dx, dy, ha, va, bb, dist)
        score, dx, dy, ha, va, bb, dist = best
        if score >= 1e6:
            print(f'warning: no free place for the label of {r.gene}', flush=True)
        arrow = dict(arrowstyle='-', color=INK2, lw=0.5, shrinkA=0, shrinkB=3.5) if dist > 10 else None
        ax.annotate(r.gene, (r.x_mean_count, r.y_gain), xytext=(dx, dy), textcoords='offset points', ha=ha, va=va,
                    fontsize=7, color=INK, zorder=6, arrowprops=arrow)
        placed.append(bb)
        print(f'label {r.gene}: offset ({dx:.0f}, {dy:.0f}) pt, grey points covered {int((score % 1e6) // 100)}', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', action='append', required=True, help='TAG=<dataset folder>')
    ap.add_argument('--genes', required=True, help='gene_maps/genes.tsv (genes to highlight, column dataset = TAG)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--dpi', type=int, default=200)
    a = ap.parse_args()
    out = a.out.rstrip('/') + '/'
    os.makedirs(out, exist_ok=True)
    sel = pd.read_csv(a.genes, sep='\t')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'pdf.fonttype': 42, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                         'xtick.color': INK2, 'ytick.color': INK2})
    fig, axes = plt.subplots(1, len(a.dataset), figsize=(5.2 * len(a.dataset), 4.4), sharey=True, squeeze=False)
    tabs, panels = [], []
    for ax, spec in zip(axes[0], a.dataset):
        tag, d = spec.split('=', 1)
        name = os.path.basename(d.rstrip('/'))
        t, n_dom = gene_table(d)
        t, b = bins(t)
        rho, p = stats.spearmanr(t.x_mean_count, t.y_gain)
        print(f'{name}: {len(t)} genes, {n_dom} domain superpixels; Spearman(x, y) = {rho:.3f} (p = {p:.3g})', flush=True)
        b.insert(0, 'dataset', name); b['spearman_x_y'] = rho
        tabs.append(b)
        hi = t[t.gene.isin(sel[sel.dataset == tag].gene)]
        ax.axhline(0, color=INK2, lw=1, zorder=1)
        ax.scatter(t.x_mean_count, t.y_gain, s=10, color=POINT, edgecolor='none', zorder=2, label='evaluation gene')
        ax.plot(b.x_median, b.median_y, color=LINE, lw=2, marker='o', ms=4, zorder=3, label='median per bin (10 equal-count bins)')
        ax.scatter(hi.x_mean_count, hi.y_gain, s=28, color=ACCENT, edgecolor='white', lw=0.8, zorder=4, label='gene-map genes')
        panels.append((ax, t, b, hi))   # labels are placed after the layout is final (place_labels)
        ax.set_xscale('log')
        ax.set_xlabel('mean count per superpixel, downsampled input (log)')
        ax.set_title(f'{name}  (Spearman ρ = {rho:.3f}, {len(t)} genes)', fontsize=9, color=INK)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', color='#e6e6e6', lw=0.6)
    axes[0, 0].set_ylabel('HIPT Pearson (ref > 0) − best of gaussian 8 / 16 µm')
    axes[0, 0].legend(loc='lower right', frameon=False, fontsize=7)
    fig.tight_layout()
    fig.canvas.draw()
    for ax, t, b, hi in panels:
        place_labels(fig, ax, t, b, hi)
    for ext in ('pdf', 'png'):
        fig.savefig(out + f'gain_vs_expression.{ext}', dpi=a.dpi, facecolor='white')
    pd.concat(tabs, ignore_index=True).to_csv(out + 'gain_bins.tsv', sep='\t', index=False, float_format='%.6g')
    print(pd.concat(tabs, ignore_index=True).round(4).to_string(index=False))


if __name__ == '__main__':
    main()
