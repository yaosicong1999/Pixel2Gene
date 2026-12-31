"""Gene maps for genes chosen by a fixed rule, from the arrays the evaluation scored (evaluation/run_evaluation.sh).

Two steps, so the genes are fixed before anything is drawn:
  select  writes <out>genes.tsv (8 genes per dataset); plot never changes it.
  plot    reads genes.tsv and draws gene_maps_<tag>.{pdf,png}.

Domain: the evaluation superpixels, i.e. labels >= 0 in evaluation/nmi/seed0/labels/original.pickle (mask-small-locs_hs,
single-bin in the input and in the truth). Values: truth and input counts of single-bin superpixels inside the mask
(baselines/common.load_bins, as evaluation/score_per_gene.py), predictions from <run>/cnts-super/<gene>.pickle.

Rule 1 (cluster-enriched): the 5 largest reference clusters (seed-0 labels of the original data, by superpixel count).
On the original data, library size = total counts over all genes of the truth cnts.parquet per superpixel; superpixels
with library size 0 are left out of this step. Normalised value = log1p(count / library size x median library size),
median over the domain superpixels with library size > 0. Enrichment of a gene for cluster c = mean normalised value
inside c - mean outside c (domain). Clusters in order of size, largest first, each takes its highest-enrichment gene
not yet taken. Label "C<id>-enriched" (reference cluster ID).
Rule 2 (accuracy quantiles): HIPT's per-gene Pearson (truth > 0) from per_gene_run_hipt.tsv; the genes at the 10th,
50th and 90th percentiles by nearest rank (rank = ceil(p / 100 x n), ascending); a gene already chosen is replaced by
the nearest free rank (the higher rank first on a tie). Labels "HIPT r P10" / "P50" / "P90".
Per-gene Pearson values are read from the evaluation's per_gene_*.tsv, never recomputed.

usage: python paper/evaluation/plot_gene_maps.py select --dataset TAG=<dataset folder> ... --out <OUT>
       python paper/evaluation/plot_gene_maps.py plot   --dataset TAG=<dataset folder> ... --out <OUT>
<dataset folder>: holds config-style layout inputs/, inputs_original/, run/, run_<baseline>/, run_sprod/, evaluation/.
"""
import argparse
import glob
import math
import os
import pickle
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, 'baselines'))
import common as bc  # noqa: E402

COLS = [('original', 'Reference (original data)'), ('downsampled', 'Downsampled'), ('run_hipt', 'Pixel2Gene (HIPT)'),
        ('run_gaussian_8um', 'Gaussian 8 µm'), ('run_gaussian_16um', 'Gaussian 16 µm'), ('run_sprod', 'Sprod')]
N_CLUSTERS, PCTS = 5, (10, 50, 90)


def paths(d):
    d = d.rstrip('/') + '/'
    truth = glob.glob(d + 'inputs_original/*cnts.parquet')
    assert len(truth) == 1, truth
    return {'dir': d, 'input': d + 'inputs/', 'truth': truth[0][:-len('cnts.parquet')], 'mask': d + 'run/mask-small-locs_hs.png',
            'eval': d + 'evaluation/', 'labels': d + 'evaluation/nmi/seed0/labels/original.pickle',
            'pred': {'run_hipt': d + 'run/qc_predict_hipt/qc/', 'run_gaussian_8um': d + 'run_gaussian_8um/',
                     'run_gaussian_16um': d + 'run_gaussian_16um/', 'run_sprod': d + 'run_sprod/'}}


def domain(p):
    lab = np.asarray(pickle.load(open(p['labels'], 'rb')))
    return lab, lab >= 0


def counts_on_grid(pref, genes, mask, dom):
    """{gene: (H, W) float64, NaN outside dom}: counts of the single-bin superpixels inside mask."""
    locs, rows = bc.load_bins(pref, mask)
    v = bc.load_counts(pref, genes, rows)
    out = {}
    for j, g in enumerate(genes):
        img = np.full(mask.shape, np.nan)
        img[locs[:, 0], locs[:, 1]] = v[:, j]
        img[~dom] = np.nan
        out[g] = img
    return out


def library_size(pref, mask, dom, chunk=1000):
    """(H, W) total counts over all genes of <pref>cnts.parquet at the single-bin superpixels; NaN outside dom."""
    locs, rows = bc.load_bins(pref, mask)
    names = [c for c in pq.read_schema(pref + 'cnts.parquet').names if not c.startswith('__index')]
    tot = np.zeros(len(rows))
    for s in range(0, len(names), chunk):
        tot += bc.load_counts(pref, names[s:s + chunk], rows).sum(1, dtype=np.float64)
    img = np.full(mask.shape, np.nan)
    img[locs[:, 0], locs[:, 1]] = tot
    img[~dom] = np.nan
    return img, len(names)


def select(tag, p):
    genes = bc.read_lines(p['eval'] + 'eval-gene-names.txt')
    lab, dom = domain(p)
    mask = bc.load_mask(p['mask'])
    lib, n_all = library_size(p['truth'], mask, dom)
    use = dom & (lib > 0)
    n_zero = int((dom & (lib == 0)).sum())
    med = float(np.median(lib[use]))
    print(f'{tag}: {int(dom.sum())} domain superpixels; library size over {n_all} genes; {n_zero} with library size 0 '
          f'(left out of rule 1); median library size {med:g}', flush=True)
    raw = counts_on_grid(p['truth'], genes, mask, dom)
    x = np.stack([np.log1p(raw[g][use] / lib[use] * med) for g in genes], 1)     # (n_use, n_genes)
    sizes = pd.Series(lab[dom]).value_counts()
    sizes = sizes.sort_index().sort_values(ascending=False, kind='stable')      # by size, ties by ID
    cl = lab[use]
    rows, taken = [], set()
    for c in sizes.index[:N_CLUSTERS]:
        inside = cl == c
        m_in, m_out = x[inside].mean(0), x[~inside].mean(0)
        enr = m_in - m_out
        for j in np.argsort(-enr, kind='stable'):
            if genes[j] not in taken:
                break
        taken.add(genes[j])
        rows.append({'dataset': tag, 'rule': 'rule 1: cluster-enriched', 'label': f'C{c}-enriched', 'gene': genes[j], 'cluster': f'C{c}',
                     'cluster_superpixels': int(sizes[c]), 'enrichment': enr[j], 'mean_in': m_in[j], 'mean_out': m_out[j]})
    pg = {r: pd.read_csv(p['eval'] + f'per_gene_{r}.tsv', sep='\t').set_index('gene') for r, _ in COLS[1:]}
    hipt = pg['run_hipt'].loc[genes, 'Pearson_truthpos'].sort_values(kind='stable')
    order, n = list(hipt.index), len(hipt)
    for pct in sorted(PCTS, reverse=True):
        k = math.ceil(pct / 100 * n) - 1                                         # 0-based nearest rank
        cand = sorted(range(n), key=lambda i: (abs(i - k), -i))
        i = next(i for i in cand if order[i] not in taken)
        taken.add(order[i])
        rows.append({'dataset': tag, 'rule': 'rule 2: accuracy quantile', 'label': f'HIPT r P{pct}', 'gene': order[i],
                     'percentile_rank': f'{k + 1} of {n}' + ('' if i == k else f' -> {i + 1}')})
    t = pd.DataFrame(rows)
    for r, _ in COLS[1:]:
        for v in ('truthpos', 'all'):
            t[f'Pearson_{v}_{r}'] = [pg[r].at[g, f'Pearson_{v}'] for g in t.gene]
    t['n_domain'] = int(dom.sum()); t['n_library_size_0'] = n_zero; t['median_library_size'] = med
    return t


def plot(tag, p, t, out, dpi, cols=None):
    """cols: (run, title) panels, default COLS (all six); predictions are read only for these runs"""
    cols = cols or COLS
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'pdf.fonttype': 42})
    genes = list(t.gene)
    lab, dom = domain(p)
    mask = bc.load_mask(p['mask'])
    vals = {'original': counts_on_grid(p['truth'], genes, mask, dom), 'downsampled': counts_on_grid(p['input'], genes, mask, dom)}
    for r, d in p['pred'].items():
        if r not in [c[0] for c in cols]:
            continue
        vals[r] = {}
        for g in genes:
            img = pickle.load(open(f'{d}cnts-super/{g}.pickle', 'rb')).astype(np.float64)
            img[~dom] = np.nan
            vals[r][g] = img
    cmap = plt.get_cmap('viridis').copy(); cmap.set_bad('white')
    fig, axes = plt.subplots(len(genes), len(cols), figsize=(2.3 * len(cols) + 0.6, 2.25 * len(genes) + 0.4), squeeze=False)
    for i, row in enumerate(t.itertuples()):
        for j, (r, title) in enumerate(cols):
            ax = axes[i, j]
            img = vals[r][row.gene]
            hi = float(np.nanpercentile(img[dom], 99))
            ax.imshow(np.ma.masked_invalid(img), cmap=cmap, vmin=0, vmax=hi if hi > 0 else 1, interpolation='nearest', rasterized=True)
            ax.set_aspect('equal'); ax.set_axis_off()
            head = f'{title}\n' if i == 0 else ''
            ax.set_title(head + ('' if r == 'original' else f"r = {getattr(row, f'Pearson_truthpos_{r}'):.3f}"), fontsize=8)
            ax.text(0.5, -0.015, f'scale 0–{hi:.3g}', transform=ax.transAxes, ha='center', va='top', fontsize=7, color='#333333')
        axes[i, 0].text(-0.05, 0.5, f'{row.gene}\n{row.label}', transform=axes[i, 0].transAxes, rotation=90, ha='right',
                        va='center', fontsize=8)
    name = os.path.basename(p['dir'].rstrip('/'))
    fig.suptitle(f'{name}: each panel scaled 0 to its 99th percentile over the domain (viridis; white = outside the domain); '
                 'r = Pearson (truth > 0) from the evaluation.\nEach panel is scaled separately; compare patterns, not brightness, across panels.',
                 fontsize=8, y=0.998)
    fig.subplots_adjust(left=0.05, right=0.995, top=0.955, bottom=0.015, wspace=0.03, hspace=0.30)
    for ext in ('pdf', 'png'):
        fig.savefig(f'{out}gene_maps_{tag}.{ext}', dpi=dpi, facecolor='white')
    plt.close(fig)
    print(f'{tag}: written {out}gene_maps_{tag}.pdf/.png', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', choices=['select', 'plot'])
    ap.add_argument('--dataset', action='append', required=True, help='TAG=<dataset folder>')
    ap.add_argument('--out', required=True)
    ap.add_argument('--dpi', type=int, default=200)
    a = ap.parse_args()
    out = a.out.rstrip('/') + '/'
    os.makedirs(out, exist_ok=True)
    ds = [(s.split('=', 1)[0], paths(s.split('=', 1)[1])) for s in a.dataset]
    if a.step == 'select':
        if os.path.exists(out + 'genes.tsv'):
            sys.exit(f'{out}genes.tsv exists: the selection is fixed once written')
        t = pd.concat([select(tag, p) for tag, p in ds], ignore_index=True)
        t.to_csv(out + 'genes.tsv', sep='\t', index=False, float_format='%.6g')
        print(t[['dataset', 'label', 'gene', 'enrichment', 'Pearson_truthpos_run_hipt']].to_string(index=False))
    else:
        t = pd.read_csv(out + 'genes.tsv', sep='\t')
        for tag, p in ds:
            plot(tag, p, t[t.dataset == tag].reset_index(drop=True), out, a.dpi)


if __name__ == '__main__':
    main()
