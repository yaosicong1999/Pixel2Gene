"""Figures of a demo/uncertainty.py run.

  python uncertainty_quantification/plot.py maps --uq S/uncertainty_<ENC>/ --pred S/qc_predict_<ENC>/qc/ \
      --genes CEACAM5,MKI67 --out maps.png [--q 0.1] [--crop r0,r1,c0,c1]
  python uncertainty_quantification/plot.py summary --uq S/uncertainty_<ENC>/ [--uq2 ...] --out summary.png
  python uncertainty_quantification/plot.py genes --uq S/uncertainty_<ENC>/ --pred S/qc_predict_<ENC>/qc/ \
      [--genes all | <file> | A,B] [--out_dir S/uncertainty_<ENC>/plots/] [--workers 8]

maps: one row per gene. Column 1: the delivered prediction (8 um superpixels). Then one column per scale: detections
(BH-adjusted p <= --q) coloured by the adjusted p; light grey: tested, not detected; dark grey: not tested (its cluster
had too few calibration units); white: not a retained location. --crop: superpixel rows and columns at 8 um.
genes: the maps figure for each gene on its own, <out_dir>/<gene>.png (one row: prediction, 8, 16, 32 um).
summary: per scale and gene set, within-cluster FDR against the held-out counts and power (and the reference columns
when the run had --reference), at each alpha.
"""
import argparse
import functools
import json
import os
import pickle
from multiprocessing import Pool

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm, ListedColormap  # noqa: E402

NOT_UNIT, TESTED, NOT_TESTED = '#ffffff', '#e8e8e8', '#8c8c8c'


@functools.lru_cache(maxsize=None)
def tested_image(uq, um, shape):
    """1 tested, 0 not tested, -1 no unit; for maps written before they stored `tested`: from units and clusters."""
    u = np.load(f'{uq}units_{um}um.npz')
    C = pd.read_csv(f'{uq}clusters.tsv', sep='\t')
    C = C[C.scale_um == um].set_index(['direction', 'cluster']).calibrated
    ok = np.array([C.get((1 - h, c), 0) for h, c in zip(u['half'], u['cluster'])], np.int8)
    T = np.full(shape, -1, np.int8)
    T[u['row'], u['col']] = ok
    return T


def load_map(uq, um, gene):
    z = np.load(f'{uq}maps_{um}um/{gene}.npz')
    q = z['q']
    T = z['tested'] if 'tested' in z.files else tested_image(uq, um, tuple(q.shape))
    return np.where(T == 1, q, np.nan), T


def gene_list(arg, uq):
    if arg == 'all':
        return list(pd.read_csv(uq + 'genes.tsv', sep='\t').gene.drop_duplicates())
    if os.path.exists(arg):
        return [l.strip() for l in open(arg) if l.strip()]
    return arg.split(',')


def maps(a):
    uq = a.uq.rstrip('/') + '/'
    figure(gene_list(a.genes, uq), a, a.out)


def figure(genes, a, out):
    uq = a.uq.rstrip('/') + '/'
    scales = json.load(open(uq + 'params.json'))['scales_um']
    crop = [int(x) for x in a.crop.split(',')] if a.crop else None
    bg = ListedColormap([NOT_UNIT, NOT_TESTED, TESTED])
    norm = LogNorm(vmin=a.qmin, vmax=a.q)
    fig, axes = plt.subplots(len(genes), 1 + len(scales), figsize=(3.2 * (1 + len(scales)), 3.0 * len(genes)),
                             squeeze=False)
    for i, g in enumerate(genes):
        pred = np.asarray(pickle.load(open(f"{a.pred.rstrip('/')}/cnts-super/{g}.pickle", 'rb')), np.float32)
        H, W = pred.shape
        r0, r1, c0, c1 = crop if crop else (0, H, 0, W)
        ax = axes[i, 0]
        v = pred[r0:r1, c0:c1]
        im = ax.imshow(v, cmap='viridis', vmin=0, vmax=np.nanpercentile(v, 99) or None, interpolation='nearest')
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        ax.set_ylabel(g, fontsize=12)
        if i == 0:
            ax.set_title('prediction (8 um)')
        for j, um in enumerate(scales):
            s = um // 8
            q, T = load_map(uq, um, g)
            ext = (0, T.shape[1] * s, T.shape[0] * s, 0)          # coarse cells drawn on the 8 um grid
            ax = axes[i, 1 + j]
            ax.imshow(T + 1, cmap=bg, vmin=0, vmax=2, extent=ext, interpolation='nearest')
            det = np.where(q <= a.q, np.maximum(q, a.qmin), np.nan)
            im = ax.imshow(det, cmap='magma', norm=norm, extent=ext, interpolation='nearest')
            ax.set_xlim(c0, c1); ax.set_ylim(r1, r0)
            n_det, n_t = int((q <= a.q).sum()), int((T == 1).sum())
            nt = int((T == 0).sum())
            ax.set_xlabel(f'{n_det:,} of {n_t:,} detected' + (f'; {nt:,} not tested' if nt else ''), fontsize=8)
            if i == 0:
                ax.set_title(f'{um} um: q <= {a.q:g}')
            if j == len(scales) - 1:
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02, label='adjusted p')
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    fig.text(0.01, 0.005, f'light grey: tested, not detected; dark grey: not tested (too few calibration units); '
             f'white: not a retained location', fontsize=8)
    fig.tight_layout(rect=(0, 0.02 if len(genes) > 1 else 0.07, 1, 1))
    fig.savefig(out, dpi=a.dpi)
    plt.close(fig)
    print(out, flush=True)


A = {}


def one_gene(g):
    figure([g], A['a'], f"{A['out_dir']}{g}.png")


def genes(a):
    """One figure per gene, in parallel."""
    uq = a.uq.rstrip('/') + '/'
    out_dir = (a.out_dir or uq + 'plots/').rstrip('/') + '/'
    os.makedirs(out_dir, exist_ok=True)
    gl = gene_list(a.genes, uq)
    A.update({'a': a, 'out_dir': out_dir})
    with Pool(a.workers) as pool:
        for _ in pool.imap_unordered(one_gene, gl, chunksize=4):
            pass
    print(f'{len(gl)} figures -> {out_dir}')


def summary(a):
    runs = [(r.rstrip('/') + '/', l) for r, l in zip([a.uq] + (a.uq2 or []), (a.labels or '').split(',') + [''] * 9)]
    S = []
    for r, label in runs:
        d = pd.read_csv(r + 'summary.tsv', sep='\t')
        d['run'] = label or os.path.basename(r.rstrip('/'))
        S.append(d)
    S = pd.concat(S)
    cols = [('within_cluster_FDR_D', 'within-cluster FDR (held-out counts)'), ('power_D', 'power (held-out counts)')]
    if 'power_ref' in S:
        cols += [('FDP_call_weighted_ref', 'FDP (reference counts)'), ('power_ref', 'power (reference counts)')]
    sets = list(S.gene_set.unique())
    fig, axes = plt.subplots(len(sets), len(cols), figsize=(3.6 * len(cols), 3.0 * len(sets)), squeeze=False)
    for i, gs in enumerate(sets):
        for j, (c, title) in enumerate(cols):
            ax = axes[i, j]
            for (run, sc), g in S[S.gene_set == gs].groupby(['run', 'scale_um']):
                ax.plot(g.alpha, g[c], marker='o', label=f'{run} {sc} um' if len(runs) > 1 else f'{sc} um')
            if c.startswith('within'):
                ax.plot([0, S.alpha.max()], [0, S.alpha.max()], ls='--', c='k', lw=0.8)
            ax.set_xlabel('alpha'); ax.set_title(f'{gs}: {title}', fontsize=9)
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(a.out, dpi=a.dpi)
    print(a.out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    m = sub.add_parser('maps')
    m.add_argument('--uq', required=True); m.add_argument('--pred', required=True, help='S/qc_predict_<ENC>/qc/')
    m.add_argument('--genes', required=True, help='comma-separated, or a file with one gene per line')
    m.add_argument('--q', type=float, default=0.1); m.add_argument('--qmin', type=float, default=1e-4)
    m.add_argument('--crop', default=None); m.add_argument('--out', required=True); m.add_argument('--dpi', type=int, default=150)
    g = sub.add_parser('genes')
    g.add_argument('--uq', required=True); g.add_argument('--pred', required=True, help='S/qc_predict_<ENC>/qc/')
    g.add_argument('--genes', default='all', help="'all' (every gene of genes.tsv), a file, or comma-separated")
    g.add_argument('--out_dir', default=None, help='default: <uq>/plots/'); g.add_argument('--workers', type=int, default=8)
    g.add_argument('--q', type=float, default=0.1); g.add_argument('--qmin', type=float, default=1e-4)
    g.add_argument('--crop', default=None); g.add_argument('--dpi', type=int, default=100)
    s = sub.add_parser('summary')
    s.add_argument('--uq', required=True); s.add_argument('--uq2', nargs='*'); s.add_argument('--labels', default=None)
    s.add_argument('--out', required=True); s.add_argument('--dpi', type=int, default=150)
    a = ap.parse_args(argv)
    {'maps': maps, 'genes': genes, 'summary': summary}[a.cmd](a)


if __name__ == '__main__':
    main()
