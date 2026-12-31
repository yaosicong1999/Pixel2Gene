"""Fig. 2 sensitivity analysis: whole-slide 10-fold ensemble vs out-of-fold predictions, and
smoothing baselines with and without the bin's own counts. CPU only; no training.

Fold design (paper models): GroupKFold(10) over the training-mask (filter_he_qc) bins, groups =
8 x 8-superpixel blocks (64 um); each training-mask bin is held out by exactly one fold. The
tissue mask (mask-small-hs) also contains QC-excluded bins that no fold trained on.

Predictions scored (300 Fig. 2b genes, the Fig. 2b metric definitions: truth not clipped, counts
scaled to sum 1 over bins with truth > 0, Moran's I on 1x/2x/4x sum-pooled superpixels = 8/16/32 um):
  ensemble   mean of the 10 fold models' whole-slide predictions (= the paper's prediction)
  oof        each training-mask bin takes the fold that held it out; other tissue bins keep the ensemble
  baselines  smoothing of the downsampled observed counts (revision2_benchmark_downsampled_*):
             gaussian  normalized convolution; leave-self-out = centre weight set to 0
             knn       mean of the k spatially nearest bins; leave-self-out = bin itself excluded
             hknn      mean of the k nearest bins in HIPT feature space (z-scored, PCA 50);
                       leave-self-out = each fold predicts its held-out bins from its training bins,
                       bins outside the training mask from all training-mask bins
Also: per fold, in-sample (its training bins) vs held-out (its test bins) median Pearson, and
the ensemble on tissue bins outside the training mask next to the downsampled observation.

usage: python fig2_oof.py --inputs <package>/inputs/ --fold_pred <dir with filter_he_qc_fold_k/> \
           --out <dir> [--check_ensemble <combined cnts-super dir>]
"""
import argparse
import os
import time
import numpy as np
import pandas as pd
from scipy import stats, sparse
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
import plot_comparison_downsampled_xenium as P
from impute_by_basic import get_embeddings
from utils import load_mask, load_pickle, save_pickle, read_lines, write_lines

GAUSS_SIGMAS = [0.5, 1, 2, 4, 8, 16]          # superpixels (8 um)
KNN_KS = [5, 9, 25, 49, 100, 200, 400]
HKNN_KS = [5, 10, 25, 50, 100, 200]
MORAN = {1: 'Morans I-16', 2: 'Morans I-32', 4: 'Morans I-64'}   # 8 / 16 / 32 um
MAIN = ['Pearson Correlation', 'Spearman Correlation', 'Cosine Similarity', 'RMSE', 'MAE']


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


# ---------------- metrics: plot_comparison_downsampled_xenium.calculate_metrics without SSIM ----------------
def score(truth0, pred0, mask, full=True):
    truth, pred = truth0.copy(), pred0.copy()
    c = np.nanpercentile(truth, 100)
    truth = np.clip(truth, 0, c); pred = np.clip(pred, 0, c)
    truth[~mask] = np.nan; pred[~mask] = np.nan
    truth = truth / np.nansum(truth) * 1e6; pred = pred / np.nansum(pred) * 1e6
    v = ~np.isnan(truth) & (truth != 0) & ~np.isnan(pred)
    t, p = truth[v], pred[v]
    t, p = t / np.sum(t), p / np.sum(p)
    out = {'Pearson Correlation': stats.pearsonr(t, p)[0]}
    if full:
        out['Spearman Correlation'] = stats.spearmanr(t, p)[0]
        out['Cosine Similarity'] = np.dot(t, p) / (np.linalg.norm(t) * np.linalg.norm(p))
        out['RMSE'] = np.sqrt(mean_squared_error(t, p))
        out['MAE'] = mean_absolute_error(t, p)
    return out


def morans(img, o_mask):
    x = np.where(o_mask, img, np.nan)
    return {lab: P.fast_morans_i_with_nans(x if s == 1 else P.pool_matrix(x, s, method='sum')) for s, lab in MORAN.items()}


def score_genes(truth, pred, o_mask, eval_mask, genes, full=True, moran=True):
    rows = {}
    for i, g in enumerate(genes):
        r = score(truth[g], pred(i, g), eval_mask, full)
        if moran:
            r.update(morans(pred(i, g), o_mask))
        rows[g] = r
    return pd.DataFrame(rows).T


# ---------------- data ----------------
def images(pref, genes, mask, chunk=100):
    """(H, W) float64 count images on the superpixel grid, as load_image_data builds them."""
    locs, rows = P.handle_locations(pref, factor=16)
    out = {}
    for s in range(0, len(genes), chunk):
        part = genes[s:s + chunk]
        vals = pd.read_parquet(f'{pref}cnts.parquet', columns=part).iloc[rows]
        for g in part:
            img = np.full(mask.shape, np.nan)
            img[locs[:, 0], locs[:, 1]] = vals[g]
            img[~mask] = np.nan
            out[g] = img.astype(np.float64)
    return out, locs


def fig2b_genes(O, D):
    o_genes, d_genes = read_lines(f'{O}gene-names.txt'), set(read_lines(f'{D}gene-names.txt'))
    sel = [g for g in o_genes if g in d_genes][:300]
    cdf = pd.read_csv(f'{O}count_df.tsv', sep='\t')
    return cdf.loc[cdf['gene_name'].isin(sel), 'gene_name'].tolist()


# ---------------- baselines ----------------
def gaussian_pred(x_img, support, domain, sigma, self_weight):
    """Normalized convolution; self_weight=False drops the centre of the kernel."""
    num = gaussian_filter(np.where(support, x_img, 0.0), sigma, mode='constant')
    den = gaussian_filter(support.astype(np.float64), sigma, mode='constant')
    if not self_weight:
        delta = np.zeros((int(8 * sigma) * 2 + 3,) * 2); c = delta.shape[0] // 2; delta[c, c] = 1
        g0 = gaussian_filter(delta, sigma, mode='constant')[c, c]
        num = num - g0 * np.where(support, x_img, 0.0)
        den = den - g0 * support
    out = np.full(domain.shape, np.nan)
    v = domain & (den > 1e-12)
    out[v] = num[v] / den[v]
    return out


def averager(nbr, n_cols):
    """Row-normalized sparse matrix from a (n_query, k) neighbour index array."""
    n, k = nbr.shape
    return sparse.csr_matrix((np.full(n * k, 1.0 / k, dtype=np.float32), nbr.ravel(), np.arange(0, n * k + 1, k)),
                             shape=(n, n_cols))


def drop_self(idx, self_idx, k):
    """First k neighbours that are not the query's own bin (self_idx = -1 when the query has no bin)."""
    keep = idx != self_idx[:, None]
    order = np.argsort(~keep, axis=1, kind='stable')          # kept ones first, original order
    return np.take_along_axis(idx, order, 1)[:, :k]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--inputs', required=True)
    ap.add_argument('--fold_pred', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--check_ensemble', default=None)
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--n_genes', type=int, default=None, help='smoke test: first n genes only')
    a = ap.parse_args()
    IN, OUT = a.inputs.rstrip('/') + '/', a.out.rstrip('/') + '/'
    os.makedirs(OUT, exist_ok=True)
    O, D = IN + 'original/CRC-P2-', IN + 'downsampled/CRC-P2-downsampled-'
    hs = load_mask(f'{D}mask-small-hs.png', verbose=False)
    qc = load_mask(f'{D}mask-small-filter_he_qc.png', verbose=False)
    tr = [load_mask(f'{D}mask-small-filter_he_qc_train_fold_{k}.png', verbose=False) for k in range(10)]
    te = [load_mask(f'{D}mask-small-filter_he_qc_test_fold_{k}.png', verbose=False) for k in range(10)]
    genes = fig2b_genes(O, D)
    cl_genes = read_lines(f'{D}gene-names.txt')[:300]
    if a.n_genes:
        genes, cl_genes = genes[:a.n_genes], cl_genes[:a.n_genes]
    U = list(dict.fromkeys(genes + cl_genes))
    log(f'{len(genes)} Fig. 2b genes, {len(cl_genes)} clustering genes, {len(U)} in total')

    truth, _ = images(O, U, hs)
    down, dlocs = images(D, U, hs)
    o_mask = ~np.isnan(truth[U[0]])
    support = ~np.isnan(down[U[0]])                       # tissue superpixels that carry a downsampled bin
    info = {'tissue (mask-small-hs) bins': int(hs.sum()), 'training mask (filter_he_qc) bins': int(qc.sum()),
            'tissue bins outside training mask': int((hs & ~qc).sum()),
            'tissue superpixels with an original bin (scored)': int(o_mask.sum()),
            'tissue superpixels with a downsampled bin': int(support.sum()),
            'scored superpixels inside training mask': int((o_mask & qc).sum()),
            'scored superpixels outside training mask': int((o_mask & ~qc).sum())}
    for k in range(10):
        info[f'fold {k} train / test bins'] = f'{int(tr[k].sum())} / {int(te[k].sum())}'
    pd.Series(info).to_csv(OUT + 'masks.tsv', sep='\t', header=False)
    log(info)

    # ---- per-fold predictions -> ensemble and out-of-fold ----
    fold = {g: [load_pickle(f'{a.fold_pred}filter_he_qc_fold_{k}/cnts-super/{g}.pickle', verbose=False).astype(np.float16)
                for k in range(10)] for g in U}
    ens = {g: np.nanmean(fold[g], axis=0).astype(np.float16) for g in U}       # as combine_kfolds.py
    oof = {}
    for g in U:
        x = ens[g].copy()
        for k in range(10):
            x[te[k]] = fold[g][k][te[k]]
        oof[g] = x
    if a.check_ensemble:
        same = sum(np.array_equal(ens[g], load_pickle(f'{a.check_ensemble}{g}.pickle', verbose=False), equal_nan=True) for g in U)
        log(f'ensemble identical to {a.check_ensemble}: {same} of {len(U)} genes')
    as_pred = lambda d: (lambda i, g: np.where(hs, d[g], np.nan).astype(np.float64))

    res = {}
    res['P2G ensemble'] = score_genes(truth, as_pred(ens), o_mask, o_mask, genes)
    res['P2G out-of-fold'] = score_genes(truth, as_pred(oof), o_mask, o_mask, genes)
    res['Downsampled observed'] = score_genes(truth, lambda i, g: down[g], o_mask, hs, genes)
    log('ensemble / OOF / downsampled scored')

    # ---- in-sample vs held-out, per fold (fold k's own model, training-mask bins only) ----
    gap = []
    for k in range(10):
        pk = lambda i, g, k=k: np.where(hs, fold[g][k], np.nan).astype(np.float64)
        ins = score_genes(truth, pk, o_mask, o_mask & tr[k], genes, full=False, moran=False)['Pearson Correlation'].astype(float)
        out = score_genes(truth, pk, o_mask, o_mask & te[k], genes, full=False, moran=False)['Pearson Correlation'].astype(float)
        # control for region: the same held-out bins scored with each single other fold model j, which trained
        # on them (one model each, so no ensemble averaging); per-gene r averaged over the 9 j
        seen = np.mean([score_genes(truth, lambda i, g, j=j: np.where(hs, fold[g][j], np.nan).astype(np.float64),
                                    o_mask, o_mask & te[k], genes, full=False, moran=False)['Pearson Correlation'].astype(float)
                        for j in range(10) if j != k], axis=0)
        seen = pd.Series(seen, index=out.index)
        gap.append({'fold': k, 'in-sample median r': ins.median(), 'held-out median r': out.median(),
                    'gap': ins.median() - out.median(), 'per-gene gap median': (ins - out).median(),
                    'same bins: single models that trained on them, median r': seen.median(),
                    'same bins: seen - unseen, per-gene median': (seen - out).median()})
    gap = pd.DataFrame(gap); gap.to_csv(OUT + 'insample_vs_heldout.tsv', sep='\t', index=False)
    log('in-sample vs held-out done')

    # ---- QC-excluded tissue bins (never trained on) ----
    outside = o_mask & ~qc
    qc_rows = {'P2G ensemble': score_genes(truth, as_pred(ens), o_mask, outside, genes, full=False, moran=False),
               'Downsampled observed': score_genes(truth, lambda i, g: down[g], o_mask, hs & ~qc, genes, full=False, moran=False),
               'P2G ensemble (inside training mask)': score_genes(truth, as_pred(ens), o_mask, o_mask & qc, genes, full=False, moran=False),
               'P2G out-of-fold (inside training mask)': score_genes(truth, as_pred(oof), o_mask, o_mask & qc, genes, full=False, moran=False),
               'Downsampled observed (inside training mask)': score_genes(truth, lambda i, g: down[g], o_mask, hs & qc, genes, full=False, moran=False)}
    pd.DataFrame({k: v['Pearson Correlation'].astype(float).median() for k, v in qc_rows.items()}, index=['median r']).T \
        .to_csv(OUT + 'by_region.tsv', sep='\t')

    # ---- baselines ----
    sup_idx = np.argwhere(support)                         # (n_bins, 2) row-major
    n_sup = len(sup_idx)
    sup_id = np.full(hs.shape, -1); sup_id[support] = np.arange(n_sup)
    query = np.argwhere(hs)                                # predictions for every tissue superpixel
    X = np.stack([down[g][support] for g in U], 1).astype(np.float32)        # (n_bins, |U|)
    makers = {}                                            # setting -> function returning {gene: image}

    def from_matrix(Y):
        imgs = {}
        for j, g in enumerate(U):
            img = np.full(hs.shape, np.nan); img[hs] = Y[:, j]
            imgs[g] = img.astype(np.float16).astype(np.float64)              # saved as float16 like P2G
        return imgs

    grid = []
    # Gaussian
    for sigma in GAUSS_SIGMAS:
        for selfw in (True, False):
            name = f'gaussian sigma={sigma:g} ' + ('with self' if selfw else 'leave-self-out')
            makers[name] = lambda sigma=sigma, selfw=selfw: {g: gaussian_pred(down[g], support, hs, sigma, selfw).astype(np.float16).astype(np.float64) for g in U}
            imgs = makers[name]()
            grid.append((name, 'Gaussian', selfw, score_genes(truth, lambda i, g: imgs[g], o_mask, o_mask, genes, full=False, moran=False)))
    log('gaussian grid done')
    # spatial kNN
    tree = cKDTree(sup_idx)
    _, idx = tree.query(query, k=max(KNN_KS) + 1)
    self_q = sup_id[query[:, 0], query[:, 1]]
    for kk in KNN_KS:
        for selfw in (True, False):
            name = f'spatial kNN k={kk} ' + ('with self' if selfw else 'leave-self-out')
            makers[name] = lambda kk=kk, selfw=selfw: from_matrix(averager(idx[:, :kk] if selfw else drop_self(idx, self_q, kk), n_sup) @ X)
            imgs = makers[name]()
            grid.append((name, 'Spatial kNN', selfw, score_genes(truth, lambda i, g: imgs[g], o_mask, o_mask, genes, full=False, moran=False)))
    log('spatial kNN grid done')
    # histology kNN
    E = get_embeddings(D, emb_type='hipt_raw').astype(np.float32)          # (H, W, 579), as the model reads it
    Z = E[hs]; Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-6)
    Z = PCA(n_components=50, random_state=0).fit_transform(Z).astype(np.float32)
    zid = np.full(hs.shape, -1); zid[hs] = np.arange(hs.sum())
    Zq, Zs = Z, Z[zid[support]]                           # queries: tissue superpixels; candidates: bins
    kmax = max(HKNN_KS)
    nn = NearestNeighbors(n_neighbors=kmax + 1, algorithm='brute', n_jobs=a.threads).fit(Zs)
    hidx = nn.kneighbors(Zq, return_distance=False)
    log('histology kNN neighbours (all bins) done')
    # fold version: test_k queries vs train_k bins; outside-training queries vs all training-mask bins
    fidx = np.full((len(query), kmax), -1, dtype=np.int64)
    sup_in = lambda m: np.flatnonzero(m[support])         # candidate bin ids inside mask m
    for name_m, qmask, cmask in [(f'fold {k}', te[k], tr[k]) for k in range(10)] + [('outside', hs & ~qc, qc)]:
        qi = np.flatnonzero(qmask[hs])                     # positions in query order (row-major over hs)
        ci = sup_in(cmask)
        nnk = NearestNeighbors(n_neighbors=kmax, algorithm='brute', n_jobs=a.threads).fit(Zs[ci])
        fidx[qi] = ci[nnk.kneighbors(Zq[qi], return_distance=False)]
    assert (fidx >= 0).all()
    log('histology kNN neighbours (fold version) done')
    for kk in HKNN_KS:
        for selfw in (True, False):
            name = f'histology kNN k={kk} ' + ('with self' if selfw else 'leave-self-out (fold)')
            makers[name] = lambda kk=kk, selfw=selfw: from_matrix(averager(hidx[:, :kk] if selfw else fidx[:, :kk], n_sup) @ X)
            imgs = makers[name]()
            grid.append((name, 'Histology kNN', selfw, score_genes(truth, lambda i, g: imgs[g], o_mask, o_mask, genes, full=False, moran=False)))
    log('histology kNN grid done')

    gtab = pd.DataFrame([{'setting': n, 'family': f, 'with self': s, 'median Pearson': d['Pearson Correlation'].astype(float).median()}
                         for n, f, s, d in grid])
    gtab.to_csv(OUT + 'baseline_grid.tsv', sep='\t', index=False)
    best = gtab.loc[gtab.groupby(['family', 'with self'])['median Pearson'].idxmax()]
    best_imgs = {}
    for _, b in best.iterrows():
        imgs = best_imgs[b['setting']] = makers[b['setting']]()
        res[f"{b['family']} ({'with self' if b['with self'] else 'leave-self-out'}): {b['setting']}"] = \
            score_genes(truth, lambda i, g: imgs[g], o_mask, o_mask, genes)
    log('best baselines scored in full')

    # ---- predictions for Fig. 2c clustering (top 300 of the gene list) ----
    def dump(name, getter):
        d = f'{OUT}nmi/{name}/'
        os.makedirs(d + 'cnts-super', exist_ok=True)
        for g in cl_genes:
            save_pickle(getter(g).astype(np.float16), f'{d}cnts-super/{g}.pickle')
        write_lines(cl_genes, f'{d}predict-gene-names.txt')
    dump('p2g_ensemble', lambda g: ens[g]); dump('p2g_oof', lambda g: oof[g])
    for _, b in best.iterrows():
        dump(b['setting'].replace(' ', '_').replace('=', ''), lambda g, s=b['setting']: best_imgs[s][g])
    write_lines([b['setting'].replace(' ', '_').replace('=', '') for _, b in best.iterrows()], OUT + 'nmi/best_baselines.txt')

    med = pd.DataFrame({k: v[MAIN + list(MORAN.values())].astype(float).median() for k, v in res.items()}).T
    med.to_csv(OUT + 'summary_medians.tsv', sep='\t')
    save_pickle({k: v for k, v in res.items()}, OUT + 'per_gene_metrics.pickle')
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 20)
    print(med.to_string(float_format=lambda v: f'{v:.4g}'))
    print(gap.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    print(best.to_string(index=False))
    log('done')


if __name__ == '__main__':
    main()
