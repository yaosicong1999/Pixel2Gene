"""Clustering methods side by side, observed and enhanced data with identical settings (Fig. 4b-d, 5b, 5e, 8). Reads only; the
figures' own clusters are not touched.

Input of every method: the predicted genes; no normalization, no log1p. Observed = raw counts of the superpixels with exactly
one bin inside the tissue mask; enhanced = predictions of all superpixels of the tissue mask. For speed the values are
rotated to their principal components (unscaled) and the last ones, which hold 0.1 % of the variance, are left out
(--variance 1 keeps everything).

  method           k-means                                   then
  mbkm_ward_1      MiniBatch, 50 clusters, n_init 3          ward tree, clusters < 1 % merged       (Fig. 2c, 3b)
  km_ward_1        full, 50 clusters, n_init 10              ward tree, clusters < 1 % merged       (Fig. 5 and 8 now)
  km_ward_0.5      the same 50 clusters                      ward tree, clusters < 0.5 % merged
  km_ward_0.1      the same 50 clusters                      ward tree, clusters < 0.1 % merged
  km_average_0.5   the same 50 clusters                      average linkage, cosine distance, cut to k, < 0.5 % merged into the
                                                             most similar cluster (Methods text, without its log1p)
  km_direct        full, k clusters, n_init 10               nothing (Fig. 4 now)
k is the figure's: Gastric, HBC and HK3039 18, HK2844 15, HLC 10. The first four methods use threshold_merge of
evaluation/cluster_nmi.py, which can end with fewer clusters.

  cluster  --sample --source observed|enhanced --seed --root --out    -> <out>/labels/<sample>_<source>_seed<s>.npz, .json
  plot     --out [--sample]                                           -> <out>/<sample>.png (seed 0), <out>/metrics.tsv
metrics.tsv, one row per sample, method, source and seed:
  clusters, largest_pct, smallest_pct
  same_neighbour       share of adjacent superpixel pairs in the same cluster (higher = smoother, not better by itself)
  NMI_to_seed0         stability of the method
  NMI_to_other_source  observed against enhanced, same method and seed
  NMI_to_joint         HLC only: the published joint Xenium + Visium HD clusters
  structure_jaccard    best single cluster against a published structure: TLS (Gastric), glomeruli (HK3039, HK2844), both from revision 1's
                       enhanced clusters, so these favour methods close to revision 1; airway epithelium (HLC) from the joint clusters
"""
import argparse
import glob
import json
import os
import re
import time

import numpy as np

import figpanels as fp
from figpanels import f4
import figdata

SAMPLES = {'Gastric': ('fig4', 'xenium/Gastric', 18), 'HBC': ('fig4', 'xenium/HBC', 18), 'HK3039': ('fig5', 'cosmx/HK3039', 18),
           'HK2844': ('fig5', 'cosmx/HK2844', 15), 'HLC': ('fig8', 'visiumhd/HLC', 10)}
PALETTE = {'HK3039': 'Gastric', 'HK2844': 'Gastric', 'HLC': 'HBC', 'Gastric': 'Gastric', 'HBC': 'HBC'}
METHODS = {'mbkm_ward_1': 'MiniBatch 50, Ward, 1%', 'km_ward_1': 'K-means 50, Ward, 1%', 'km_ward_0.5': 'K-means 50, Ward, 0.5%',
           'km_ward_0.1': 'K-means 50, Ward, 0.1%', 'km_average_0.5': 'K-means 50, average cosine, 0.5%', 'km_direct': 'K-means, k direct'}
GLOM = (136, 61, 56)


def rotate(x, keep, chunk=50000):
    """x (n, g) float32 -> principal component scores, loadings, mean, variance kept. x is overwritten to save memory."""
    mean = x.mean(0, dtype=np.float64)
    cov = np.zeros((x.shape[1],) * 2)
    for s in range(0, len(x), chunk):
        y = x[s:s + chunk] - mean
        cov += y.T @ y
    w, v = np.linalg.eigh(cov / len(x))
    w, v = np.clip(w[::-1], 0, None), v[:, ::-1]
    cum = np.cumsum(w) / w.sum()
    r = x.shape[1] if keep >= 1 else min(int(np.searchsorted(cum, keep)) + 1, x.shape[1])
    v, m = v[:, :r].astype(np.float32), mean.astype(np.float32)
    for s in range(0, len(x), chunk):
        x[s:s + chunk, :r] = (x[s:s + chunk] - m) @ v
    return np.ascontiguousarray(x[:, :r]), v, m, float(cum[r - 1])


def average_cosine(c, size, k, min_fraction):
    """50 centroids in gene space -> cluster of each: average linkage on cosine distance, then small clusters merged."""
    from scipy.cluster.hierarchy import fcluster, linkage
    c = c.astype(np.float64) + 1e-9                          # an all-zero centroid has no direction
    to = np.unique(fcluster(linkage(c, method='average', metric='cosine'), k, 'maxclust'), return_inverse=True)[1]
    while True:
        ids = np.unique(to)
        n = np.array([size[to == i].sum() for i in ids])
        if len(ids) < 2 or n.min() >= int(min_fraction * size.sum()):
            return to
        m = np.stack([np.average(c[to == i], axis=0, weights=np.maximum(size[to == i], 1e-9)) for i in ids])
        m /= np.linalg.norm(m, axis=1, keepdims=True)
        j = int(n.argmin())
        sim = m @ m[j]
        sim[j] = -np.inf
        to[to == ids[j]] = ids[int(sim.argmax())]


def run_cluster(a):
    import sys
    from scipy.cluster.hierarchy import linkage
    from sklearn.cluster import KMeans, MiniBatchKMeans
    import common as bc
    sys.path.insert(0, os.path.join(f4.REPO, 'evaluation'))
    from cluster_nmi import threshold_merge
    from utils import sort_labels
    t0 = time.time()
    say = lambda *m: print(f'[{time.time() - t0:6.0f} s]', *m, flush=True)
    _, ds, k = SAMPLES[a.sample]
    pref, pred, bad = figdata.find(a.root, ds, 'in_sample')
    if pred is None:
        raise SystemExit(f'{a.sample}: {bad}')
    mask = bc.load_mask(pref + 'mask-small-hs.png')
    genes = bc.read_lines(pred + 'predict-gene-names.txt')
    if a.source == 'observed':
        sp, rows = bc.load_bins(pref, mask)
        x = bc.load_counts(pref, genes, rows)
    else:
        sp = np.argwhere(mask)
        x = np.empty((len(sp), len(genes)), np.float32)
        for j, g in enumerate(genes):
            x[:, j] = f4.load_map(pred, g, mask)[mask]
    assert np.isfinite(x).all(), 'undefined values inside the tissue mask'
    empty = float((x == 0).all(1).mean())
    say(f'{a.sample} {a.source}: {x.shape[0]} superpixels ({100 * empty:.2f} % without counts), {x.shape[1]} genes')
    x, v, mean, kept = rotate(x, a.variance)
    say(f'{x.shape[1]} components hold {100 * kept:.2f} % of the variance')
    info = {'sample': a.sample, 'source': a.source, 'seed': a.seed, 'k': k, 'pred': pred, 'genes': len(genes), 'superpixels': len(sp),
            'without_counts': empty, 'components': x.shape[1], 'variance_kept': kept, 'methods': {}}
    out = {}

    def add(name, lab, **more):
        lab = sort_labels(np.asarray(lab).astype(int))[0]
        n = np.bincount(lab)
        out[name] = lab.astype(np.int8)
        info['methods'][name] = {'sizes': n.tolist(), **more}
        say(f'{name}: {len(n)} clusters (asked for {k}), sizes (%) {np.round(100 * n / len(lab), 2).tolist()}', more)

    km = MiniBatchKMeans(n_clusters=50, n_init=3, random_state=a.seed).fit(x)
    lab, t = threshold_merge(linkage(km.cluster_centers_, method='ward'), km.labels_, x, k)
    add('mbkm_ward_1', lab, threshold=float(t))
    km = KMeans(n_clusters=50, n_init=10, random_state=a.seed).fit(x)
    size = np.bincount(km.labels_, minlength=50)
    say(f'k-means 50: {km.n_iter_} iterations, {(size < 0.01 * len(x)).sum()} of 50 clusters below 1 %')
    z = linkage(km.cluster_centers_, method='ward')
    for f in (1, 0.5, 0.1):
        lab, t = threshold_merge(z, km.labels_, x, k, min_fraction=f / 100)
        add(f'km_ward_{f:g}', lab, threshold=float(t))
    add('km_average_0.5', average_cosine(km.cluster_centers_ @ v.T + mean, size, k, 0.005)[km.labels_])
    km = KMeans(n_clusters=k, n_init=10, random_state=a.seed).fit(x)
    add('km_direct', km.labels_, inertia=float(km.inertia_), iterations=int(km.n_iter_))
    d = a.out.rstrip('/') + '/labels/'
    os.makedirs(d, exist_ok=True)
    name = f'{d}{a.sample}_{a.source}_seed{a.seed}'
    json.dump(info, open(name + '.json', 'w'), indent=1)
    np.savez_compressed(name + '.part.npz', superpixels=sp.astype(np.int16), shape=mask.shape, **out)
    os.replace(name + '.part.npz', name + '.npz')              # a finished file is complete
    say('done')


def image(z, m):
    img = np.full(tuple(z['shape']), -1)
    img[z['superpixels'][:, 0], z['superpixels'][:, 1]] = z[m]
    return img


def smooth(x):
    s = n = 0
    for p, q in ((x[1:], x[:-1]), (x[:, 1:], x[:, :-1])):
        v = (p >= 0) & (q >= 0)
        s, n = s + (p[v] == q[v]).sum(), n + v.sum()
    return s / max(n, 1)


def published(sample):
    p = f'{fp.HERE}/{SAMPLES[sample][0]}/r1_panels/{sample}_'
    old = {s: fp.cluster_labels(fp.read(f'{p}clusters_{s}.png'), PALETTE[sample])
           for s in ('observed', 'joint', 'enhanced') if os.path.exists(f'{p}clusters_{s}.png')}
    if sample == 'Gastric':
        ref = old['enhanced'] == 17
    elif sample == 'HLC':
        ref = old['joint'] == 8
    elif sample in ('HK3039', 'HK2844'):
        g = fp.read(p + 'glomeruli.png').astype(int)         # its own window, not that of the cluster panels
        ref = ((g - GLOM) ** 2).sum(-1) < 100, ~(g >= 250).all(-1)
    else:
        ref = None
    return old, ref


def run_plot(a):
    import pandas as pd
    from sklearn.metrics import normalized_mutual_info_score
    import figfont
    figfont.use()
    plt, out, rows = f4.plt, a.out.rstrip('/') + '/', []

    def nmi(p, q):
        v = (p >= 0) & (q >= 0)
        return normalized_mutual_info_score(p[v], q[v]) if v.any() else np.nan
    for s in [a.sample] if a.sample else SAMPLES:
        files = {}
        for f in glob.glob(f'{out}labels/{s}_*_seed*.npz'):
            m = re.fullmatch(rf'{s}_(observed|enhanced)_seed(\d+)\.npz', os.path.basename(f))
            if m:
                files[m[1], int(m[2])] = np.load(f)
        if not files:
            print(f'{s}: no results yet')
            continue
        old, ref = published(s)
        fg = next((files[k] for k in sorted(files) if k[0] == 'enhanced'), None)
        shape = tuple(next(iter(files.values()))['shape'])
        if fg is None and (old['enhanced'].shape != shape or isinstance(ref, tuple)):
            print(f'{s}: waiting for the enhanced data')
            continue
        r = c = 0
        if old['enhanced'].shape != shape:
            r, c, agree = fp.place(old['enhanced'] >= 0, image(fg, 'km_direct') >= 0)
            print(f'{s}: published window starts at row {r}, column {c}; tissue agreement {agree:.4f}')
            assert agree > 0.95, 'the tissue mask does not fit the published panel'
        crop = lambda x: fp.window(x, r, c, old['enhanced'].shape, -1)
        if isinstance(ref, tuple):
            tissue = crop(image(fg, 'km_direct')) >= 0
            gr, gc, agree = fp.place(ref[1], tissue)
            print(f'{s}: glomeruli panel at row {gr}, column {gc} of the window; tissue agreement {agree:.4f}')
            assert agree > 0.95, 'the tissue mask does not fit the published glomeruli panel'
            ref = fp.window(ref[0], -gr, -gc, tissue.shape, False)
        first = {}
        for m in METHODS:
            lab = {k: crop(image(z, m)) for k, z in files.items()}
            for (src, seed), x in sorted(lab.items()):
                n = np.bincount(x[x >= 0])
                other = lab.get(({'observed': 'enhanced', 'enhanced': 'observed'}[src], seed))
                row = {'sample': s, 'method': m, 'source': src, 'seed': seed, 'clusters': int((n > 0).sum()), 'largest_pct': 100 * n.max() / n.sum(),
                       'smallest_pct': 100 * n[n > 0].min() / n.sum(), 'same_neighbour': smooth(x),
                       'NMI_to_seed0': nmi(lab[src, 0], x) if (src, 0) in lab else np.nan,
                       'NMI_to_other_source': nmi(x, other) if other is not None else np.nan}
                if 'joint' in old:
                    row['NMI_to_joint'] = nmi(old['joint'], x)
                if ref is not None:
                    v = ref & (x >= 0)
                    hit = np.bincount(x[v], minlength=len(n))
                    row['structure_jaccard'] = (hit / np.maximum(n + v.sum() - hit, 1)).max()
                rows.append(row)
            first[m] = {src: lab.get((src, 0)) for src in ('observed', 'enhanced')}
        h, w = old['enhanced'].shape
        tall = h > w
        n = len(METHODS) + 1
        fig, ax = plt.subplots(2 if tall else n, n if tall else 2, figsize=(3.4 * n, 2 * (3.4 * h / w + .5)) if tall else (2 * 6.5, n * (6.5 * h / w + .35)), squeeze=False)
        for q in ax.flat:
            q.set_axis_off()
        for i, m in enumerate([None] + list(METHODS)):
            for j, src in enumerate(('observed', 'enhanced')):
                q = ax[j, i] if tall else ax[i, j]
                if m is None:
                    q.imshow(f4.colour(old[src]), interpolation='nearest')
                    q.set_title(f'{src}, published', fontsize=11)
                    continue
                x = first[m][src]
                if x is None:
                    continue
                e = first[m]['enhanced']
                e = f4.align(old['enhanced'], e, 20) if e is not None else None
                x = e if src == 'enhanced' else f4.align(e if e is not None else old['observed'], x, 20)
                q.imshow(f4.colour(x), interpolation='nearest')
                q.set_title(f'{src}, {METHODS[m]}\n{len(np.unique(x[x >= 0]))} clusters', fontsize=11)
        fig.suptitle(f'{s}, seed 0, k = {SAMPLES[s][2]}. Enhanced colours follow the published enhanced panel; observed colours follow the enhanced panel of the same method', fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, .985))
        fig.savefig(f'{out}{s}.png', dpi=170)
        plt.close(fig)
    if not rows:
        return
    t = pd.DataFrame(rows)
    t.to_csv(out + ('metrics.tsv' if not a.sample else f'metrics_{a.sample}.tsv'), sep='\t', index=False, float_format='%.4f')
    cols = [q for q in t.columns if q not in ('sample', 'method', 'source', 'seed')]
    print('mean over the seeds\n' + t.groupby(['sample', 'method', 'source'], sort=False)[cols].mean().round(3).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', choices=['cluster', 'plot'])
    ap.add_argument('--sample', choices=list(SAMPLES))
    ap.add_argument('--source', choices=['observed', 'enhanced'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--variance', type=float, default=0.999)
    ap.add_argument('--root')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    (run_cluster if a.step == 'cluster' else run_plot)(a)


if __name__ == '__main__':
    main()
