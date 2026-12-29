"""Supplementary figure: glomerular morphometry from the final Fig. 5 clusters (600-epoch models, km_ward_0.5, seed 0).

The glomeruli are those of the Fig. 5 glomeruli panels (fig5_cluster_panels.py): the glomerular cluster is the enhanced
cluster with the best overlap (Jaccard) with the published glomeruli, split by tree_domains.find_glomeruli (revision 1's rules).
Descriptive only: one section per condition, so no test and no P value (letter, R1 #4).
Left: area of each glomerulus (box = quartiles, line = median, whiskers = most extreme values within 1.5 IQR of the box,
dots = all glomeruli, jittered). Right: glomeruli per mm2 of tissue (tissue = superpixels in the tissue mask).

usage: python glomeruli_morphometry.py --labels <epochs600>/compare_clusterings/labels --out <dir> [--method km_ward_0.5]
writes <out>/{per_glomerulus,summary}.tsv and morphometry.{pdf,png}
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import compare_clusterings as cc  # noqa: E402
import figfont  # noqa: E402
import figpanels as fp  # noqa: E402
from figpanels import f4  # noqa: E402
from tree_domains import GLOM, UM, find_glomeruli  # noqa: E402

NAMES = {'HK3039': 'HK3039\n(healthy)', 'HK2844': 'HK2844\n(T2D)'}
COLS = ('#72C3CD', '#EE9F92')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--labels', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--method', default='km_ward_0.5', choices=list(cc.METHODS))
    a = ap.parse_args()
    out = a.out.rstrip('/') + '/'
    os.makedirs(out, exist_ok=True)
    rows, per = [], []
    for s in NAMES:
        x = cc.image(np.load(f'{a.labels}/{s}_enhanced_seed0.npz'), a.method)
        im = fp.read(f'{fp.HERE}/fig5/r1_panels/{s}_glomeruli.png').astype(int)
        old_g = ((im - GLOM) ** 2).sum(-1) < 100
        gr, gc, agree = fp.place(~(im >= 250).all(-1), x >= 0)
        assert agree > 0.95, 'the tissue mask does not fit the published glomeruli panel'
        n = np.bincount(x[x >= 0])
        w = fp.window(x, gr, gc, old_g.shape, -1)
        hit = np.bincount(w[old_g & (w >= 0)], minlength=len(n))
        jac = hit / np.maximum(n + old_g.sum() - hit, 1)
        _, reg = find_glomeruli(x == jac.argmax())
        area = np.array([q.area for q in reg]) * UM ** 2
        mm2 = (x >= 0).sum() * UM ** 2 / 1e6
        rows.append({'sample': s, 'method': a.method, 'seed': 0, 'jaccard': jac.max(), 'glomeruli': len(reg), 'tissue_mm2': mm2,
                     'density_per_mm2': len(reg) / mm2, 'median_area_um2': np.median(area),
                     'q25_area_um2': np.percentile(area, 25), 'q75_area_um2': np.percentile(area, 75),
                     'min_area_um2': area.min(), 'max_area_um2': area.max()})
        per += [{'sample': s, 'glomerulus': i, 'row': q.centroid[0], 'col': q.centroid[1], 'area_um2': q.area * UM ** 2,
                 'eccentricity': q.eccentricity, 'equivalent_diameter_um': (4 * q.area / np.pi) ** 0.5 * UM} for i, q in enumerate(reg, 1)]
    rows, per = pd.DataFrame(rows), pd.DataFrame(per)
    rows.to_csv(out + 'summary.tsv', sep='\t', index=False, float_format='%.5g')
    per.to_csv(out + 'per_glomerulus.tsv', sep='\t', index=False, float_format='%.5g')
    print(rows.T.to_string())

    figfont.use()
    plt = f4.plt
    d = rows.set_index('sample')
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.9))
    b = ax[0].boxplot([per.area_um2[per['sample'] == s] / 1e4 for s in NAMES], widths=0.5, patch_artist=True, showfliers=False,
                      whis=1.5, medianprops=dict(color='#1A1A1A', lw=1.8))
    for q, col in zip(b['boxes'], COLS):
        q.set_facecolor(col)
    rng = np.random.default_rng(0)
    for i, s in enumerate(NAMES, 1):
        y = per.area_um2[per['sample'] == s] / 1e4
        ax[0].scatter(i + rng.uniform(-0.16, 0.16, len(y)), y, s=6, c='#333333', lw=0, alpha=0.45, zorder=3)
    ax[0].set_ylabel('Area of a glomerulus (10$^4$ µm$^2$)', fontsize=11)
    ax[0].set_ylim(0)
    ax[1].bar([1, 2], [d.density_per_mm2[s] for s in NAMES], width=0.5, color=COLS, edgecolor='#1A1A1A')
    for i, s in enumerate(NAMES, 1):
        ax[1].text(i, d.density_per_mm2[s] * 1.02, f'{d.density_per_mm2[s]:.2f}', ha='center', va='bottom', fontsize=11)
    ax[1].set_ylabel('Glomeruli per mm$^2$ of tissue', fontsize=11)
    ax[1].set_ylim(0, d.density_per_mm2.max() * 1.15)
    for q in ax:
        q.set_xticks([1, 2])
        q.set_xticklabels([f'{NAMES[s]}\nn = {int(d.glomeruli[s])}' for s in NAMES], fontsize=11)
        q.set_xlim(0.4, 2.6)
        q.spines[['top', 'right']].set_visible(False)
    fig.tight_layout(w_pad=3)
    for e in ('pdf', 'png'):
        fig.savefig(f'{out}morphometry.{e}', dpi=300)


if __name__ == '__main__':
    main()
