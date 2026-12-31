"""Gene-level reliability score of the current HIPT fold models, recomputed from per-fold predictions.

Definition: point 2 of reliability.py on branch repro/reliability-outputs (commit fa71331), not merged; the functions
measured_superpixels, cnts_index, load_counts, oof_index, oof_column, column_pearson, block_sums and gene_scores below
are copied from there unchanged.
  training superpixels  superpixels holding exactly one spot of <run>/locs.tsv (locs // 16, as the training code) that
                        lie in the union of the k test-fold masks <run>/mask-small-qc_test_fold_<f>.png
  OOF prediction        the value of the per-fold map of the model whose test fold holds the superpixel
                        (<oof_preds>/qc_fold_<f>/cnts-super/<gene>.pickle, float16)
  score_8um             Pearson of OOF prediction vs input count (<run>/cnts.parquet) over all training superpixels,
                        zeros included, no clipping, no normalisation
  score_32um            the same over 4 x 4-superpixel blocks aligned at (0, 0), both summed over the training superpixels
                        of each block, over the blocks holding at least one training superpixel
  percentile_<scale>    100 x (average rank - 0.5) / n among the genes with a finite score

Check before scoring (the run stops if it fails): for --check_genes genes (random, seed 0), the mean of the k fold maps,
computed as core/combine_kfolds.py does (np.nanmean of the float16 maps, cast to float16), must equal the existing
ensemble map (--ensemble, <run>/qc_predict_hipt/qc/cnts-super/) within --tol (default 0: identical) and have the same NaNs.

Then, against the evaluation (--eval, <dataset>/evaluation_allgenes/): accuracy = Pearson_truthpos of
per_gene_run_hipt.tsv; Spearman rho of each score with accuracy,
partial rho given log10 expression (evaluation/gene_predictability.partial_spearman), and rho of expression alone, for two
expression covariates: log10 mean_measured (mean count over the training superpixels; the old analysis' definition, primary)
and log10 mean count of input_gene_stats.tsv.

Writes to --out: oof_predictions.npy (float16, training superpixels x genes, row-major), oof_index.npz (superpixels,
fold), oof_genes.txt, ensemble_check.tsv, gene_reliability.tsv, reliability_vs_accuracy.tsv, named_genes.tsv
(--named genes: percentiles and scores), info.json.
With --reuse_oof an existing <out>/oof_predictions.npy is used and the fold maps are not read (no check).

usage: python paper/evaluation/gene_reliability.py --run <dataset>/run/ --oof_preds <dataset>/evaluation_reliability/oof_preds/ \\
         --ensemble <dataset>/run/qc_predict_hipt/qc/ --eval <dataset>/evaluation_allgenes/ --out <dataset>/evaluation_reliability/ \\
         [--named IGHM,SPP1,MGP,...] [--workers 16]
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in ('../core', 'evaluation'):
    if os.path.join(REPO, _p) not in sys.path:
        sys.path.insert(0, os.path.join(REPO, _p))
from utils import load_mask, read_lines  # noqa: E402  (core/)

SCALE_UM = {1: '8um', 2: '16um', 4: '32um', 8: '64um'}


def scale_label(s):
    return SCALE_UM.get(s, f'{8 * s}um')


# ---- copied unchanged from fa71331:reliability.py ----------------------------------------------------------------
def measured_superpixels(data_pref, factor=16):
    """(n, 2) int superpixels (row, col) holding exactly one spot and their (n,) row positions in cnts, as the training
    code (utils.remove_duplicate_locs); positions sorted."""
    from utils import load_locs
    locs_df = load_locs(data_pref)
    locs = np.stack([locs_df['y'], locs_df['x']], axis=-1)
    locs //= factor
    locs = locs.round().astype(int)
    _, idx, cnt = np.unique(locs, axis=0, return_index=True, return_counts=True)
    rows = np.sort(idx[cnt == 1])
    cidx = cnts_index(data_pref)
    if cidx is not None and (len(cidx) != len(locs_df) or not (cidx == locs_df.index).all()):
        raise ValueError(f'{data_pref}: the cnts row index differs from the locs index; rows would be misaligned')
    return locs[rows], rows


def cnts_index(data_pref):
    if os.path.isfile(f'{data_pref}cnts.parquet'):
        idx = pd.read_parquet(f'{data_pref}cnts.parquet', columns=[]).index
        return None if isinstance(idx, pd.RangeIndex) else idx
    return None


def load_counts(data_pref, genes, rows, chunk=500):
    """(len(rows), len(genes)) float64 counts at the given cnts row positions, columns in gene order."""
    out = np.empty((len(rows), len(genes)), np.float64)
    if os.path.isfile(f'{data_pref}cnts.parquet'):
        for s in range(0, len(genes), chunk):
            out[:, s:s + chunk] = pd.read_parquet(f'{data_pref}cnts.parquet', columns=genes[s:s + chunk]).to_numpy(np.float64)[rows]
    else:
        df = pd.read_csv(f'{data_pref}cnts.tsv', sep='\t', index_col=0, usecols=None)
        out[:] = df[genes].to_numpy(np.float64)[rows]
    return out


def oof_index(data_pref, name, k, shape, measured_sp):
    """Training superpixels in row-major order and their test fold (int8), or None when the test-fold masks are
    missing."""
    files = [f'{data_pref}mask-small-{name}_test_fold_{f}.png' for f in range(k)]
    if not all(os.path.exists(f) for f in files):
        return None
    measured = np.zeros(shape, bool)
    measured[measured_sp[:, 0], measured_sp[:, 1]] = True
    fold = np.full(shape, -1, np.int8)
    for f, path in enumerate(files):
        m = load_mask(path, verbose=False)
        assert m.shape == shape, f'{path}: shape {m.shape}, prediction grid {shape}'
        assert not (m & (fold >= 0)).any(), f'{path}: superpixels in two test folds'
        fold[m] = f
    sel = (fold >= 0) & measured
    rc = np.argwhere(sel).astype(np.int32)
    return {'superpixels': rc, 'fold': fold[sel], 'files': files,
            'n_test_not_measured': int(((fold >= 0) & ~measured).sum())}


def oof_column(fold_maps, idx):
    """fold_maps: {fold: (H, W) map}; returns the float16 OOF vector (NaN where the fold's map is missing)."""
    rc, fold = idx['superpixels'], idx['fold']
    out = np.full(len(rc), np.nan, np.float16)
    for f, m in fold_maps.items():
        s = fold == f
        out[s] = m[rc[s, 0], rc[s, 1]]
    return out


def column_pearson(x, y):
    """Pearson per column of two (n, g) float64 arrays; NaN where a column is constant."""
    xm = x - x.mean(0)
    ym = y - y.mean(0)
    r = (xm * ym).sum(0) / np.sqrt((xm * xm).sum(0) * (ym * ym).sum(0))
    r[(np.ptp(x, 0) == 0) | (np.ptp(y, 0) == 0)] = np.nan
    return np.clip(r, -1.0, 1.0)


def block_sums(rc, s, width):
    """Sparse (n_blocks_kept, n) indicator of s x s blocks (aligned at (0, 0)) and the number of kept blocks."""
    from scipy import sparse
    nbw = -(-width // s)
    b = (rc[:, 0] // s).astype(np.int64) * nbw + rc[:, 1] // s
    ub, inv = np.unique(b, return_inverse=True)
    B = sparse.csr_matrix((np.ones(len(b)), (inv, np.arange(len(b)))), shape=(len(ub), len(b)))
    return B, len(ub)


def gene_scores(oof, genes, data_pref, measured_rows_train, rc, width, scales=(1,), chunk=500):
    """The gene_reliability table (see the module docstring)."""
    from scipy.stats import rankdata
    blocks = {s: block_sums(rc, s, width) for s in scales if s != 1}
    res = {f'score_{scale_label(s)}': np.full(len(genes), np.nan) for s in scales}
    mean_meas, det = np.empty(len(genes)), np.empty(len(genes))
    for s0 in range(0, len(genes), chunk):
        g = genes[s0:s0 + chunk]
        y = load_counts(data_pref, g, measured_rows_train)
        x = oof[:, s0:s0 + len(g)].astype(np.float64)
        mean_meas[s0:s0 + len(g)] = y.mean(0)
        det[s0:s0 + len(g)] = (y > 0).mean(0)
        for s in scales:
            if s == 1:
                r = column_pearson(x, y)
            else:
                B = blocks[s][0]
                r = column_pearson(np.asarray(B @ x), np.asarray(B @ y))
            res[f'score_{scale_label(s)}'][s0:s0 + len(g)] = r
    t = pd.DataFrame({'gene': genes})
    for s in scales:
        t[f'score_{scale_label(s)}'] = res[f'score_{scale_label(s)}']
    t['n_superpixels'] = len(rc)
    for s in scales:
        if s != 1:
            t[f'n_blocks_{scale_label(s)}'] = blocks[s][1]
    t['mean_measured'] = mean_meas
    t['detection_rate'] = det
    for s in scales:
        v = t[f'score_{scale_label(s)}'].to_numpy()
        ok = np.isfinite(v)
        p = np.full(len(v), np.nan)
        p[ok] = 100.0 * (rankdata(v[ok], method='average') - 0.5) / ok.sum()
        t[f'percentile_{scale_label(s)}'] = p
    return t
# ---- end of the copied functions ---------------------------------------------------------------------------------


def load_map(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


def gene_oof(gene, oof_dir, name, k, idx, ensemble_dir):
    """OOF vector of one gene; with ensemble_dir, also the comparison of the fold mean with the ensemble map."""
    maps = [load_map(f'{oof_dir}{name}_fold_{f}/cnts-super/{gene}.pickle').astype(np.float16) for f in range(k)]
    col = oof_column(dict(enumerate(maps)), idx)
    chk = None
    if ensemble_dir is not None:
        mean = np.nanmean(maps, axis=0).astype(np.float16)          # as core/combine_kfolds.py process_gene
        ens = load_map(f'{ensemble_dir}cnts-super/{gene}.pickle')
        fin = np.isfinite(mean) & np.isfinite(ens)
        d = np.abs(mean[fin].astype(np.float64) - ens[fin].astype(np.float64))
        chk = {'gene': gene, 'shape_equal': mean.shape == ens.shape, 'nan_pattern_equal': bool((np.isnan(mean) == np.isnan(ens)).all()),
               'n_finite': int(fin.sum()), 'max_abs_diff': float(d.max()) if len(d) else np.nan,
               'n_differing': int((d > 0).sum()), 'max_abs_ensemble': float(np.abs(ens[fin]).max()) if fin.any() else np.nan}
    return col, chk


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', required=True, help='<dataset>/run/ (locs.tsv, cnts.parquet, test-fold masks)')
    ap.add_argument('--oof_preds', required=True, help='folder with qc_fold_<f>/cnts-super/ per-fold maps')
    ap.add_argument('--ensemble', required=True, help='<run>/qc_predict_hipt/qc/ (the combined maps)')
    ap.add_argument('--eval', required=True, help='<dataset>/evaluation_allgenes/')
    ap.add_argument('--out', required=True)
    ap.add_argument('--name', default='qc')
    ap.add_argument('--k', type=int, default=10)
    ap.add_argument('--check_genes', type=int, default=20)
    ap.add_argument('--tol', type=float, default=0.0)
    ap.add_argument('--named', default='')
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--reuse_oof', action='store_true')
    a = ap.parse_args()
    from joblib import Parallel, delayed
    from gene_predictability import partial_spearman
    run, oofd, ens = [p.rstrip('/') + '/' for p in (a.run, a.oof_preds, a.ensemble)]
    ev, out = a.eval.rstrip('/') + '/', a.out.rstrip('/') + '/'
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    info = {'args': vars(a)}
    genes = read_lines(f'{ens}predict-gene-names.txt')
    if not a.reuse_oof:
        for f in range(a.k):
            gf = read_lines(f'{oofd}{a.name}_fold_{f}/predict-gene-names.txt')
            assert gf == genes, f'fold {f}: predicted genes differ from the ensemble'
    shape = load_map(f'{ens}cnts-super/{genes[0]}.pickle').shape
    measured_sp, measured_rows = measured_superpixels(run)
    idx = oof_index(run, a.name, a.k, shape, measured_sp)
    assert idx is not None, 'test-fold masks missing'
    pos = np.full(shape, -1, np.int64)
    pos[measured_sp[:, 0], measured_sp[:, 1]] = measured_rows
    rows_train = pos[idx['superpixels'][:, 0], idx['superpixels'][:, 1]]
    info.update({'n_genes': len(genes), 'grid': list(shape), 'n_measured_superpixels': int(len(measured_rows)),
                 'n_training_superpixels': int(len(idx['superpixels'])), 'test_superpixels_not_measured': idx['n_test_not_measured'],
                 'training_per_fold': {int(f): int((idx['fold'] == f).sum()) for f in range(a.k)}})
    print(f"{len(genes)} genes; grid {shape}; {len(measured_rows)} measured superpixels; {len(idx['superpixels'])} training "
          f"superpixels ({idx['n_test_not_measured']} test-fold superpixels not measured)", flush=True)

    if a.reuse_oof:
        oof = np.load(f'{out}oof_predictions.npy')
        assert read_lines(f'{out}oof_genes.txt') == genes and oof.shape == (len(idx['superpixels']), len(genes))
        z = np.load(f'{out}oof_index.npz')
        assert (z['superpixels'] == idx['superpixels']).all() and (z['fold'] == idx['fold']).all()
    else:
        chk_genes = sorted(np.random.default_rng(0).choice(genes, a.check_genes, replace=False).tolist())
        res = Parallel(n_jobs=a.workers)(delayed(gene_oof)(g, oofd, a.name, a.k, idx, ens) for g in chk_genes)
        chk = pd.DataFrame([r[1] for r in res])
        chk.to_csv(f'{out}ensemble_check.tsv', sep='\t', index=False, float_format='%.6g')
        print(chk.to_string(index=False), flush=True)
        ok = chk.shape_equal.all() and chk.nan_pattern_equal.all() and (chk.max_abs_diff <= a.tol).all()
        info['ensemble_check'] = {'genes': chk_genes, 'max_abs_diff': float(chk.max_abs_diff.max()), 'passed': bool(ok), 'tol': a.tol}
        print(f"ensemble check: max |mean of folds - ensemble| = {chk.max_abs_diff.max():.3g} over {len(chk)} genes -> "
              f"{'passed' if ok else 'FAILED'}", flush=True)
        if not ok:
            json.dump(info, open(f'{out}info.json', 'w'), indent=1)
            sys.exit('ensemble check failed: the fold maps do not reproduce the ensemble; no scores written')
        cols = Parallel(n_jobs=a.workers, batch_size=8)(delayed(gene_oof)(g, oofd, a.name, a.k, idx, None) for g in genes)
        oof = np.column_stack([c[0] for c in cols])
        del cols
        np.save(f'{out}oof_predictions.npy', oof)
        np.savez(f'{out}oof_index.npz', superpixels=idx['superpixels'], fold=idx['fold'])
        with open(f'{out}oof_genes.txt', 'w') as f:
            f.write('\n'.join(genes) + '\n')
        print(f'OOF matrix {oof.shape}, {int(np.isnan(oof).sum())} missing values ({time.time() - t0:.0f} s)', flush=True)
    info['oof_missing_values'] = int(np.isnan(oof).sum())

    tab = gene_scores(oof, genes, run, rows_train, idx['superpixels'], shape[1], scales=(1, 4))
    tab.to_csv(f'{out}gene_reliability.tsv', sep='\t', index=False, float_format='%.10g')

    acc = pd.read_csv(f'{ev}per_gene_run_hipt.tsv', sep='\t').set_index('gene')['Pearson_truthpos']
    expr = pd.read_csv(f'{ev}input_gene_stats.tsv', sep='\t').set_index('gene')['mean_count']
    df = tab.set_index('gene')[['score_8um', 'score_32um']].copy()
    df['accuracy'] = acc.reindex(df.index)
    # two expression covariates: the old analysis' (log10 mean count over the training superpixels = mean_measured; primary)
    # and log10 mean count of evaluation_allgenes/input_gene_stats.tsv
    covs = {'log10_mean_measured': np.log10(tab.set_index('gene')['mean_measured']),
            'log10_input_gene_stats': np.log10(expr.reindex(df.index))}
    for c, v in covs.items():
        df[c] = v
    rows = []
    for sc in ('score_8um', 'score_32um') + tuple(covs):
        rho, p = partial_spearman(df, 'accuracy', sc, [])
        r = {'predictor': sc, 'n_genes': int(df[['accuracy', sc]].dropna().shape[0]), 'spearman_rho': rho, 'p': p}
        if sc not in covs:
            for c in covs:
                prho, pp = partial_spearman(df, 'accuracy', sc, [c])
                r.update({f'partial_rho_given_{c}': prho, f'partial_p_given_{c}': pp})
        rows.append(r)
    assoc = pd.DataFrame(rows)
    assoc.to_csv(f'{out}reliability_vs_accuracy.tsv', sep='\t', index=False, float_format='%.6g')
    print(assoc.to_string(index=False), flush=True)
    named = [g for g in a.named.split(',') if g]
    if named:
        nt = tab.set_index('gene').reindex(named)
        nt['accuracy'] = acc.reindex(named)
        nt['in_predicted_genes'] = [g in set(genes) for g in named]
        nt.reset_index().to_csv(f'{out}named_genes.tsv', sep='\t', index=False, float_format='%.6g')
        print(nt.reset_index().to_string(index=False), flush=True)
    info['seconds'] = round(time.time() - t0)
    json.dump(info, open(f'{out}info.json', 'w'), indent=1, default=str)


if __name__ == '__main__':
    main()
