import os
import sys
import argparse
import gc
import numpy as np
from utils import load_pickle, load_mask, save_pickle, read_lines, write_lines
from joblib import Parallel, delayed, cpu_count, parallel_backend
from tqdm import tqdm
import shutil
from tqdm_joblib import tqdm_joblib  # requires install

def parse_args():
    parser = argparse.ArgumentParser(description='K-fold aggregation of gene expression data')
    parser.add_argument('--data_pref', type=str, required=True, help='Data prefix path')
    parser.add_argument('--output', type=str, required=True, help='Output directory')
    parser.add_argument('--mask_pref', type=str, default='', help='Prefix for masks')
    parser.add_argument('--k', type=int, default=10, help='Number of folds')
    parser.add_argument('--save_sd', action='store_true',
                        help='Also save the per-location SD across folds to <mask_pref>/cnts-super-sd/')
    parser.add_argument('--no_oof', action='store_true',
                        help='Do not save the out-of-fold predictions to <mask_pref>/oof/ (saved by default)')
    parser.add_argument('--oof_source', choices=['fold', 'mean'], default='fold',
                        help="value saved in <mask_pref>/oof/ at each test-fold superpixel: 'fold' = the map of the one "
                             "model not trained on it (in-sample); 'mean' = the combined map (cross-sample: no model "
                             "saw the sample, so all calibration and test units share one predictor)")
    return parser.parse_args()

def oof_index(data_pref, mask_pref, k):
    """Superpixels of the test-fold masks <data_pref>mask-small-<mask_pref>_test_fold_<f>.png, row-major (int32 row,
    col), the test fold of each (int8) and the grid shape."""
    files = [f'{data_pref}mask-small-{mask_pref}_test_fold_{f}.png' for f in range(k)]
    missing = [f for f in files if not os.path.exists(f)]
    if missing:
        sys.exit(f'[ERROR] test-fold mask missing: {missing[0]}. The out-of-fold predictions need the test-fold masks; '
                 'rerun with --no_oof to combine without them.')
    fold = None
    for f, path in enumerate(files):
        m = load_mask(path, verbose=False)
        if fold is None:
            fold = np.full(m.shape, -1, np.int8)
        if m.shape != fold.shape or (m & (fold >= 0)).any():
            sys.exit(f'[ERROR] {path}: shape differs from fold 0, or superpixels in two test folds')
        fold[m] = f
    rc = np.argwhere(fold >= 0).astype(np.int32)
    return rc, fold[rc[:, 0], rc[:, 1]], fold.shape

def process_gene(gn, k, output, mask_pref, save_sd=False, oof=None, oof_source='fold'):
    """Saves the mean of the k fold maps of one gene. With oof = oof_index(...), returns the out-of-fold vector: at each
    test-fold superpixel, the value of the map of the model whose test fold holds it (float16, as the maps); with
    oof_source='mean', the value of the combined map there instead."""
    p_list = []
    for fold in range(k):
        fold_path = f'{output}{mask_pref}_fold_{fold}/cnts-super/{gn}.pickle'
        if os.path.exists(fold_path):
            p = load_pickle(fold_path, verbose=False).astype(np.float16)
            p_list.append(p)
            os.remove(fold_path)
        else:
            print(f'[WARN] Missing: {fold_path}')

    # Sum across folds with NaN-safe addition
    p_sum = np.nanmean(p_list, axis=0)
    p_sum = p_sum.astype(np.float16)
    save_pickle(p_sum, f'{output}{mask_pref}/cnts-super/{gn}.pickle')
    if save_sd:
        # population SD over folds, computed in float32 (the mean above is unchanged)
        p_sd = np.nanstd(np.asarray(p_list, dtype=np.float32), axis=0).astype(np.float16)
        save_pickle(p_sd, f'{output}{mask_pref}/cnts-super-sd/{gn}.pickle')
    col = None
    if oof is not None:
        # main() checked that every fold map exists, so p_list[f] is the map of fold f
        rc, test_fold, shape = oof
        col = np.empty(len(rc), np.float16)
        if oof_source == 'mean':
            if p_sum.shape != shape:
                raise ValueError(f'{gn}: map shape {p_sum.shape}, test-fold masks {shape}')
            col[:] = p_sum[rc[:, 0], rc[:, 1]]
        for f in (range(k) if oof_source == 'fold' else ()):
            if p_list[f].shape != shape:
                raise ValueError(f'{gn} fold {f}: map shape {p_list[f].shape}, test-fold masks {shape}')
            s = test_fold == f
            col[s] = p_list[f][rc[s, 0], rc[s, 1]]
    del p_list, p_sum
    gc.collect()
    return col

def save_oof(cols, oof, gene_names, out_dir):
    """oof_predictions.npy ((superpixels, genes) float16, row-major), oof_index.npz (superpixels, fold), oof_genes.txt:
    the format of evaluation/gene_reliability.py, read by uncertainty_quantification/."""
    os.makedirs(out_dir, exist_ok=True)
    rc, test_fold, _ = oof
    np.savez(f'{out_dir}oof_index.npz', superpixels=rc, fold=test_fold)
    write_lines(gene_names, f'{out_dir}oof_genes.txt')
    tmp = f'{out_dir}oof_predictions.tmp.npy'
    np.save(tmp, np.stack(cols, axis=1))
    os.replace(tmp, f'{out_dir}oof_predictions.npy')
    print(f'[INFO] Out-of-fold predictions: {len(rc)} superpixels x {len(gene_names)} genes -> {out_dir}')

def main():
    args = parse_args()
    pref = args.data_pref
    output = args.output
    mask_pref = args.mask_pref
    k = args.k
    
    gene_names = read_lines(f'{output}{mask_pref}_fold_0/predict-gene-names.txt')

    oof = None
    if not args.no_oof:
        # before any fold map is removed: every map must exist, or some superpixels would get no out-of-fold value
        oof = oof_index(pref, mask_pref, k)
        missing = [f'{output}{mask_pref}_fold_{fold}/cnts-super/{gn}.pickle' for fold in range(k) for gn in gene_names
                   if not os.path.exists(f'{output}{mask_pref}_fold_{fold}/cnts-super/{gn}.pickle')]
        if missing:
            sys.exit(f'[ERROR] {len(missing)} fold maps missing, e.g. {missing[0]}; nothing was combined or removed '
                     '(--no_oof combines what exists)')
    
    os.makedirs(f'{output}{mask_pref}/cnts-super/', exist_ok=True)
    if args.save_sd:
        os.makedirs(f'{output}{mask_pref}/cnts-super-sd/', exist_ok=True)
    print(f"[INFO] Processing {len(gene_names)} genes with {k} folds...")
    
    write_lines(gene_names, f'{output}{mask_pref}/predict-gene-names.txt')

    num_cpus = cpu_count()
    print(f"[INFO] Using {num_cpus} CPU cores for parallel processing")

    with tqdm_joblib(tqdm(desc="Processing genes", total=len(gene_names))) as progress_bar:
        cols = Parallel(n_jobs=-1)(
            delayed(process_gene)(gn=gn, k=k, output=output, mask_pref=mask_pref, save_sd=args.save_sd, oof=oof,
                                  oof_source=args.oof_source)
            for gn in gene_names
        )

    if oof is not None:
        save_oof(cols, oof, gene_names, f'{output}{mask_pref}/oof/')
        write_lines([args.oof_source], f'{output}{mask_pref}/oof/oof_source.txt')
    del cols

    print("[DONE] All genes processed.")

    for fold in range(k):
        fold_dir = f'{output}{mask_pref}_fold_{fold}'
        if os.path.exists(fold_dir):
            try:
                shutil.rmtree(fold_dir)
                print(f"[INFO] Removed directory: {fold_dir}")
            except Exception as e:
                print(f"[WARN] Failed to remove {fold_dir}: {e}")

if __name__ == '__main__':
    main()
