"""Cluster maps and agreement maps from the saved seed-0 labels of evaluation/cluster_nmi.py (no re-clustering).

For each dataset (--dataset NAME=<evaluation folder>): evaluation/nmi/seed0/labels/<run>.pickle ((H, W) int, -1 outside
the domain) for the reference (original data) and five methods. Each method is matched to its own dataset's reference
by Hungarian matching on the crosstab over superpixels where both labels are >= 0 (get_aligned_labels of
shared/plot_cluster_aligned.py) and relabelled with the matched reference IDs. Cluster IDs are per dataset.
NMI in the titles: NMI_mean ± NMI_SD (5 seeds) from that dataset's summary.tsv.

Writes to --out: cluster_maps.{pdf,png}, cluster_agreement.{pdf,png}, matching.tsv.
usage: python paper/evaluation/plot_cluster_maps.py --dataset CRC-P2-downsampled=<N>/evaluation \
           --dataset MB-downsampled=<MB>/evaluation --out <OUT>
"""
import argparse
import os
import pickle
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in ('shared', '../core'):                        # plot_cluster_aligned.py (shared/) imports utils, visual (core/)
    if os.path.join(REPO, _p) not in sys.path:
        sys.path.insert(0, os.path.join(REPO, _p))
from plot_cluster_aligned import get_aligned_labels  # noqa: E402

PANELS = [('original', 'Reference (original data)'), ('downsampled', 'Downsampled'), ('run_hipt', 'Pixel2Gene (HIPT)'),
          ('run_gaussian_8um', 'Gaussian 8 µm'), ('run_gaussian_16um', 'Gaussian 16 µm'), ('run_sprod', 'Sprod')]
# one fixed 15-colour order: the 8 reference categorical hues, then 7 darker / lighter steps
PALETTE = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647',
           '#0b3f86', '#8a3a00', '#7fd3c0', '#8c6d00', '#a3165b', '#a6d96a', '#b8a6f5']
SAME, DIFF = '#257de0', '#f47230'
INK, INK2 = '#1a1a1a', '#555555'


def to_rgb(lab, colours):
    """(H, W) int labels -> (H, W, 3) floats; -1 (outside the domain) white."""
    rgb = np.ones(lab.shape + (3,))
    for k, c in enumerate(colours):
        rgb[lab == k] = matplotlib.colors.to_rgb(c)
    return rgb


def match(ref, lab):
    """method labels relabelled with the matched reference IDs; the label pairs with their superpixel counts."""
    v = (ref >= 0) & (lab >= 0)
    assert ((lab >= 0) == v).all() and ((ref >= 0) == v).all(), 'reference and method domains differ'
    new = lab.copy()
    new[v] = get_aligned_labels(ref[v], lab[v])
    ct = pd.crosstab(ref[v], lab[v])
    pairs = []
    for m in np.unique(lab[v]):
        r = int(new[v][lab[v] == m][0])
        pairs.append({'method_label': int(m), 'matched_reference_label': r, 'n_method_label': int((lab[v] == m).sum()),
                      'n_pair': int(ct.at[r, m]) if r in ct.index else 0})
    agree = 100 * float((new[v] == ref[v]).mean())
    return new, pairs, agree, int(v.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', action='append', required=True, help='NAME=<evaluation folder>')
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--dpi', type=int, default=200)
    a = ap.parse_args()
    out = a.out.rstrip('/') + '/'
    os.makedirs(out, exist_ok=True)
    plt.rcParams.update({'font.size': 9, 'text.color': INK, 'axes.titlecolor': INK, 'pdf.fonttype': 42})

    data = []
    rows = []
    for spec in a.dataset:
        name, ev = spec.split('=', 1)
        ev = ev.rstrip('/') + '/'
        summ = pd.read_csv(ev + 'summary.tsv', sep='\t').set_index('run')
        lab = {r: np.asarray(pickle.load(open(f'{ev}nmi/seed{a.seed}/labels/{r}.pickle', 'rb'))) for r, _ in PANELS}
        ref = lab['original']
        assert sorted(np.unique(ref[ref >= 0])) == list(range(len(PALETTE))), 'reference labels are not 0..14'
        maps, agrees = {'original': ref}, {}
        for r, title in PANELS[1:]:
            new, pairs, agree, n = match(ref, lab[r])
            maps[r], agrees[r] = new, agree
            for p in pairs:
                rows.append({'dataset': name, 'method': r, **p, 'n_domain': n, 'agreement_pct': round(agree, 3)})
            print(f'{name} {r}: agreement {agree:.2f}% over {n} superpixels', flush=True)
        data.append((name, summ, maps, agrees))
    pd.DataFrame(rows).to_csv(out + 'matching.tsv', sep='\t', index=False)

    def nmi(summ, r):
        return f"NMI {summ.at[r, 'NMI_mean']:.3f} ± {summ.at[r, 'NMI_SD']:.3f}"

    # figure 1: cluster maps
    n = len(data)
    fig, axes = plt.subplots(n, len(PANELS), figsize=(3.0 * len(PANELS), 3.0 * n + 1.1), squeeze=False)
    for i, (name, summ, maps, _) in enumerate(data):
        for j, (r, title) in enumerate(PANELS):
            ax = axes[i, j]
            ax.imshow(to_rgb(maps[r], PALETTE), interpolation='nearest', rasterized=True)
            ax.set_aspect('equal'); ax.set_axis_off()
            ax.set_title(title if r == 'original' else f'{title}\n{nmi(summ, r)}', fontsize=9)
        axes[i, 0].text(-0.06, 0.5, name, transform=axes[i, 0].transAxes, rotation=90, ha='right', va='center', fontsize=10)
    handles = [Patch(facecolor=c, edgecolor='none', label=f'C{k}') for k, c in enumerate(PALETTE)]
    fig.legend(handles=handles, loc='lower center', ncol=15, frameon=False, fontsize=8, handlelength=1.2, columnspacing=1.0,
               title='Reference cluster C0–C14 (methods relabelled by Hungarian matching to their own reference; '
                     'IDs are per dataset: C3 in one row is not C3 in the other)', title_fontsize=8)
    fig.subplots_adjust(left=0.04, right=0.995, top=0.94, bottom=0.12, wspace=0.04, hspace=0.25)
    for ext in ('pdf', 'png'):
        fig.savefig(out + f'cluster_maps.{ext}', dpi=a.dpi, facecolor='white')
    plt.close(fig)

    # figure 2: agreement with the reference
    meth = PANELS[1:]
    fig, axes = plt.subplots(n, len(meth), figsize=(3.0 * len(meth), 3.0 * n + 0.8), squeeze=False)
    for i, (name, summ, maps, agrees) in enumerate(data):
        ref = maps['original']
        for j, (r, title) in enumerate(meth):
            ax = axes[i, j]
            img = np.full(ref.shape, -1)
            v = ref >= 0
            img[v] = np.where(maps[r][v] == ref[v], 0, 1)
            ax.imshow(to_rgb(img, [SAME, DIFF]), interpolation='nearest', rasterized=True)
            ax.set_aspect('equal'); ax.set_axis_off()
            ax.set_title(f'{title}\n{agrees[r]:.1f}% agreement', fontsize=9)
        axes[i, 0].text(-0.06, 0.5, name, transform=axes[i, 0].transAxes, rotation=90, ha='right', va='center', fontsize=10)
    fig.legend(handles=[Patch(facecolor=SAME, label='same cluster as reference (after matching)'),
                        Patch(facecolor=DIFF, label='different cluster')], loc='lower center', ncol=2, frameon=False, fontsize=9)
    fig.subplots_adjust(left=0.05, right=0.995, top=0.93, bottom=0.08, wspace=0.04, hspace=0.25)
    for ext in ('pdf', 'png'):
        fig.savefig(out + f'cluster_agreement.{ext}', dpi=a.dpi, facecolor='white')
    plt.close(fig)
    print('written:', out)


if __name__ == '__main__':
    main()
