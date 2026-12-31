"""Accuracy against smoothness: median Pearson / Spearman (truth > 0) against median 8-um Moran's I, per dataset.

From the sweep evaluation (<dataset>/evaluation_sweep/summary.tsv: baseline settings, HIPT, downsampled input and the
reference 'original') and, for Sprod, the main evaluation (<dataset>/evaluation/summary.tsv). One line per baseline family
through its settings (points labelled by sigma or k), single markers for HIPT, the downsampled input and Sprod, a dashed
vertical line at the reference's Moran's I. The constant map is left out (Moran's I undefined).
usage: python paper/evaluation/plot_accuracy_vs_moran.py --dataset <dataset folder> ... --out <folder> [--sweep_name evaluation_sweep]
Writes <out>accuracy_vs_moran.{pdf,png} and accuracy_vs_moran.tsv.
"""
import argparse
import os
import re

import pandas as pd

FAM = [('gaussian', r'^run_gaussian_([\d.]+)um$', 'σ', '#257de0', 'µm'), ('spatial kNN', r'^run_spatialknn_k(\d+)$', 'k', '#00b894', ''),
       ('histology kNN', r'^run_histknn_k(\d+)$', 'k', '#6a4ce2', '')]
SINGLE = [('run_hipt', 'Pixel2Gene (HIPT)', '#ec4647', 'D'), ('downsampled', 'downsampled input', '#f2a600', 's'),
          ('run_sprod', 'Sprod', '#8a3a00', '^')]
YS = [('Pearson_truthpos', 'median Pearson (ref > 0)'), ('Spearman_truthpos', 'median Spearman (ref > 0)')]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', action='append', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--sweep_name', default='evaluation_sweep')
    a = ap.parse_args()
    out = a.out.rstrip('/') + '/'
    os.makedirs(out, exist_ok=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'pdf.fonttype': 42})
    rows = []
    for d in a.dataset:
        d = d.rstrip('/') + '/'
        name = os.path.basename(d.rstrip('/'))
        S = pd.read_csv(d + a.sweep_name + '/summary.tsv', sep='\t').set_index('run')
        M = pd.read_csv(d + 'evaluation/summary.tsv', sep='\t').set_index('run')
        for r in S.index:
            for f, rx, sym, _, unit in FAM:
                m = re.match(rx, r)
                if m:
                    rows.append({'dataset': name, 'kind': f, 'run': r, 'label': f'{sym}={float(m.group(1)):g}{unit}', 'setting': float(m.group(1)),
                                 'MoranI_8um': S.at[r, 'MoranI_8um'], **{y: S.at[r, y] for y, _ in YS}})
        for r, lab, _, _ in SINGLE:
            src = S if r in S.index else M
            rows.append({'dataset': name, 'kind': lab, 'run': r, 'label': lab, 'setting': None, 'MoranI_8um': src.at[r, 'MoranI_8um'],
                         **{y: src.at[r, y] for y, _ in YS}})
        rows.append({'dataset': name, 'kind': 'reference', 'run': 'original', 'label': 'reference (original data)', 'setting': None,
                     'MoranI_8um': (S if 'original' in S.index else M).at['original', 'MoranI_8um']})
    t = pd.DataFrame(rows)
    t.to_csv(out + 'accuracy_vs_moran.tsv', sep='\t', index=False, float_format='%.6g')
    names = list(dict.fromkeys(t.dataset))
    fig, axes = plt.subplots(len(YS), len(names), figsize=(5.2 * len(names), 4.0 * len(YS)), squeeze=False)
    for j, name in enumerate(names):
        q = t[t.dataset == name]
        ref = q[q.kind == 'reference'].MoranI_8um.iloc[0]
        for i, (y, yl) in enumerate(YS):
            ax = axes[i, j]
            for f, _, _, c, _ in FAM:
                s = q[q.kind == f].sort_values('setting')
                ax.plot(s.MoranI_8um, s[y], '-o', color=c, ms=3.5, lw=1.5, label=f)
                for r in s.itertuples():
                    ax.annotate(r.label, (r.MoranI_8um, getattr(r, y)), xytext=(3, 3), textcoords='offset points', fontsize=6, color='#333333')
            for r, lab, c, mk in SINGLE:
                s = q[q.run == r]
                ax.scatter(s.MoranI_8um, s[y], marker=mk, s=40, color=c, edgecolor='white', lw=0.8, zorder=5, label=lab)
            ax.axvline(ref, ls='--', color='#555555', lw=1, label="reference Moran's I")
            ax.set_xlabel("median Moran's I (8 µm)"); ax.set_ylabel(yl)
            ax.set_title(name, fontsize=9); ax.spines[['top', 'right']].set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(out + f'accuracy_vs_moran.{ext}', dpi=200, facecolor='white')
    print(t.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
