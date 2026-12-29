"""Compare observed expression against enhanced/predicted expression.

A trimmed-down sibling of plot_comparison_downsampled_xenium.py that keeps only the
Original-Observed vs prediction comparison. There is no downsampled data, no
downsampled prediction and no Xenium reference here: the ground truth is always the
observed data at `--true_pref`, and every method given by `--pred_pref` /
`--pred_method` is scored against it.

All metric functions are imported from plot_comparison_downsampled_xenium so the
numbers are identical to the existing pipeline.

The output pickle keeps the same layout as the original script, so the
plot_violin_from_pickle_*.py scripts read it without changes:

    {output}gene_metrics_comparison[_all_spots]/{mask-name|no_mask}/
        No.{start_idx}-No.{end_idx}_metrics_data.pickle

    {metric_name: DataFrame(index=gene_names, columns=methods)}

Moran's I frames carry an extra 'Original-Observed' column (Moran's I is a property
of a single image, not of a pair); the paired metrics only have the prediction
columns.

Example:
    python revision_claude_comparison_metrics.py \
        --true_pref=../../../visiumhd_heg/CRC-P2-DONE/CRC-P2- \
        --pred_pref ../../../visiumhd_heg/CRC-P2-DONE/CRC-P2_self_predict_hipt_raw/filter_he_qc/ \
        --pred_method Original-Imputation \
        --output=${output} --mask=${mask} --start_idx=0 --end_idx=100
"""

import os
import argparse
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # must precede any pyplot import, including the ones below
import matplotlib.pyplot as plt

from scipy import stats
from skimage.metrics import structural_similarity as ssim
from sklearn.metrics import mean_squared_error, mean_absolute_error
import sewar

from utils import load_pickle, save_pickle, save_image, read_lines, load_image, load_tsv, load_mask
from my_utils import img_reduce, plot_super
from plot_comparison_downsampled_xenium import (
    calculate_binary_metrics,
    fast_morans_i_with_nans,
    pool_matrix,
    load_image_data,
    handle_locations,
    plot_comparison_boxplot,
    plot_comparison_scatter,
)

TRUE_METHOD = 'Original-Observed'

MORANS_SCALES = {
    1: 'Morans I-16',
    2: 'Morans I-32',
    4: 'Morans I-64',
}
MORANS_METRICS = list(MORANS_SCALES.values())

PAIRED_METRICS = [
    'Pearson Correlation', 'Spearman Correlation', 'Cosine Similarity',
    'SSIM', 'MS-SSIM',
    'RMSE', 'MAE', 'NRMSE', 'MAPE',
    'Dice Coefficient', 'Jaccard Index', 'Chi Square', 'p_value',
]

# Metric families, so a run can skip what it does not need. MS-SSIM and the
# three Moran scales dominate the per-gene cost; cosine similarity is a dot
# product. Selecting a subset changes nothing about how the kept metrics are
# computed - the preprocessing below is lifted verbatim from
# plot_comparison_downsampled_xenium.calculate_metrics.
METRIC_GROUPS = {
    'correlation': ['Pearson Correlation', 'Spearman Correlation'],
    'cosine': ['Cosine Similarity'],
    'ssim': ['SSIM', 'MS-SSIM'],
    'distance': ['RMSE', 'MAE', 'NRMSE', 'MAPE'],
    'binary': ['Dice Coefficient', 'Jaccard Index', 'Chi Square', 'p_value'],
    'moran': list(MORANS_SCALES.values()),
}


def resolve_metrics(selection):
    """Metric-family names -> the set of individual metrics to compute."""
    if 'all' in selection:
        return set(PAIRED_METRICS) | set(MORANS_METRICS)
    wanted = set()
    for group in selection:
        wanted.update(METRIC_GROUPS[group])
    return wanted


def calculate_selected(truth0, imputed0, mask, all_spots, wanted):
    """calculate_metrics(), restricted to the requested metrics.

    Preprocessing is identical to the original, so any metric this returns has
    the same value it would have had in a full run.
    """
    truth = truth0.copy()
    imputed = imputed0.copy()

    clip_threshold = np.nanpercentile(truth, 100)
    truth = np.clip(truth, 0, clip_threshold)
    imputed = np.clip(imputed, 0, clip_threshold)
    if mask is not None:
        truth[~mask] = np.nan
        imputed[~mask] = np.nan
    truth = truth / np.nansum(truth) * 1e6
    imputed = imputed / np.nansum(imputed) * 1e6

    if all_spots:
        valid = ~np.isnan(truth) & ~np.isnan(imputed)
    else:
        valid = ~np.isnan(truth) & (truth != 0) & ~np.isnan(imputed)

    truth_valid, imputed_valid = truth[valid], imputed[valid]
    truth_norm = truth_valid / np.sum(truth_valid)
    imputed_norm = imputed_valid / np.sum(imputed_valid)

    out = {}
    if 'Pearson Correlation' in wanted:
        out['Pearson Correlation'] = stats.pearsonr(truth_norm, imputed_norm)[0]
    if 'Spearman Correlation' in wanted:
        out['Spearman Correlation'] = stats.spearmanr(truth_norm, imputed_norm)[0]
    if 'Cosine Similarity' in wanted:
        out['Cosine Similarity'] = float(
            np.dot(truth_norm, imputed_norm)
            / (np.linalg.norm(truth_norm) * np.linalg.norm(imputed_norm)))
    if 'RMSE' in wanted or 'NRMSE' in wanted:
        rmse = np.sqrt(mean_squared_error(truth_norm, imputed_norm))
        if 'RMSE' in wanted:
            out['RMSE'] = rmse
        if 'NRMSE' in wanted:
            out['NRMSE'] = rmse / np.mean(truth_norm)
    if 'MAE' in wanted:
        out['MAE'] = mean_absolute_error(truth_norm, imputed_norm)
    if 'MAPE' in wanted:
        out['MAPE'] = np.mean(np.abs((truth_norm - imputed_norm)
                                     / np.clip(truth_norm, 1e-8, None)))

    if 'SSIM' in wanted or 'MS-SSIM' in wanted:
        truth_img = np.nan_to_num(truth, nan=0).astype(np.float32)
        truth_img = truth_img / np.nanmax(truth_img).astype(np.float32)
        imputed_img = np.nan_to_num(imputed, nan=0)
        imputed_img = imputed_img / np.nanmax(imputed_img)
        if 'SSIM' in wanted:
            out['SSIM'] = ssim(truth_img, imputed_img, data_range=1,
                               full=False, win_size=7)
        if 'MS-SSIM' in wanted:
            out['MS-SSIM'] = sewar.full_ref.msssim(
                (truth_img * 255).clip(0, 255).astype(np.uint8),
                (imputed_img * 255).clip(0, 255).astype(np.uint8)).real
    return out


def is_super_resolution(pref, method):
    """Predictions live either in cnts-super/{gene}.pickle or as spot-level counts."""
    if os.path.isdir(f'{pref}cnts-super'):
        return True
    if any(os.path.isfile(f'{pref}locs{ext}') for ext in ('.parquet', '.tsv')):
        return False
    raise FileNotFoundError(
        f"No prediction data for --pred_method '{method}' at {pref}: expected either "
        f"a cnts-super/ directory (super-resolution output) or locs.parquet/locs.tsv "
        f"alongside counts (spot-level output, e.g. SAVER)."
    )


def save_comparison_plot(he, oTrue, pred_imgs, pred_methods, metrics_df,
                         outname, gn, overlay=False):
    """One row: H&E, observed, then one panel per prediction method."""
    selected = [m for m in ['Morans I-16', 'Morans I-32', 'Morans I-64',
                            'Pearson Correlation', 'Spearman Correlation',
                            'Cosine Similarity', 'SSIM']
                if m in metrics_df.columns]

    he_bg = he if overlay else None
    oTrue_img = plot_super(oTrue / np.nanmax(oTrue), truncate=[0, 100], save=False, he=he_bg)
    pred_rendered = [
        plot_super(p / np.nanmax(p), truncate=[0, 100], save=False, he=he_bg)
        for p in pred_imgs
    ]

    ncols = 2 + len(pred_rendered)
    fig, axes = plt.subplots(1, ncols, figsize=(4 * ncols, 5), constrained_layout=True)
    fig.suptitle(f"{gn}", fontsize=16, style='italic')
    axes = np.atleast_1d(axes)

    axes[0].imshow(he)
    axes[0].axis('off')
    axes[0].set_title('H&E Image', fontsize=10)

    axes[1].imshow(oTrue_img)
    axes[1].axis('off')
    save_image(oTrue_img, f"{outname}_oTrue.png")
    have_morans = [m for m in MORANS_METRICS if m in metrics_df.columns]
    if have_morans:
        morans_str = ','.join(f"{metrics_df.loc[TRUE_METHOD, m]:.4f}" for m in have_morans)
        axes[1].set_title(f"{TRUE_METHOD} \n Moran's I: {morans_str}", fontsize=10)
    else:
        axes[1].set_title(TRUE_METHOD, fontsize=10)

    for i, img in enumerate(pred_rendered):
        ax = axes[2 + i]
        ax.imshow(img)
        ax.axis('off')
        save_image(img, f"{outname}_oPred_{i}.png")
        title = pred_methods[i]
        for metric in selected:
            title += f"\n {metric}: {metrics_df.loc[pred_methods[i], metric]:.4f} "
        ax.set_title(title.strip(), fontsize=10)

    plt.savefig(f"{outname}.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {outname}.png")


def get_args():
    parser = argparse.ArgumentParser(
        description='Compare observed vs enhanced/predicted expression.')
    parser.add_argument('--true_pref', '--oTrue_pref', dest='true_pref', type=str,
                        required=True, help='Prefix of the observed (ground truth) data')
    parser.add_argument('--pred_pref', '--oPred_pref', dest='pred_pref', nargs='+',
                        required=True, help='One or more prefixes of predicted data')
    parser.add_argument('--pred_method', '--oPred_method', dest='pred_method', nargs='+',
                        required=True, help='Name for each --pred_pref, used as the column name')
    parser.add_argument('--output', type=str, required=True)
    parser.add_argument('--mask', type=str, required=True)
    parser.add_argument('--start_idx', type=int, default=0)
    parser.add_argument('--end_idx', type=int, default=20000)
    parser.add_argument('--gene_names', nargs='*', default=None,
                        help='Explicit genes to plot; disables writing the metrics pickle')
    parser.add_argument('--gene_list', type=str, default=None,
                        help='Gene-name file whose order drives --start_idx/--end_idx '
                             '(e.g. the prediction predict-gene-names.txt). Defaults to '
                             'the observed gene-names.txt. The slice is taken first, then '
                             'genes missing from the observed data or from any prediction '
                             'are dropped, so the result can be smaller than the slice.')
    parser.add_argument('--cell_type', type=str, default=None,
                        help='Sub-directory name for the per-gene plots in --gene_names mode')
    parser.add_argument('--metrics', nargs='+', default=['all'],
                        choices=['all'] + sorted(METRIC_GROUPS),
                        help='Metric families to compute (default all). MS-SSIM and '
                             'moran dominate the per-gene cost, so e.g. "--metrics '
                             'cosine" is far faster when that is all you need.')
    parser.add_argument('--factor', type=int, default=16)
    parser.add_argument('--overlay', action='store_true')
    parser.add_argument('--all_spots', action='store_true')
    parser.add_argument('--skip_gene_plot', action='store_true')
    parser.add_argument('--force', action='store_true',
                        help='Recompute even if the metrics pickle already exists')
    return parser.parse_args()


def resolve_output(args):
    output = args.output + ('gene_metrics_comparison_all_spots/' if args.all_spots
                            else 'gene_metrics_comparison/')
    output += args.mask.split('/')[-1].split('.')[0] + '/'
    return output


def select_genes(true_pref, count_df, start_idx, end_idx, gene_list=None):
    """Genes to evaluate, and the top_25/middle_50/bottom_25 bucket of each.

    The slice is taken from --gene_list (or the observed gene list) first and
    only then intersected with the observed data, so asking for 100 genes off a
    prediction's list yields at most 100 - however many that sample never
    measured.
    """
    o_genes = read_lines(f'{true_pref}gene-names.txt')
    quarter = len(o_genes) // 4
    buckets = {}
    for g in o_genes[:quarter]:
        buckets[g] = 'top_25'
    for g in o_genes[quarter:3 * quarter]:
        buckets[g] = 'middle_50'
    for g in o_genes[3 * quarter:]:
        buckets[g] = 'bottom_25'

    source = read_lines(gene_list) if gene_list else o_genes
    if gene_list:
        print(f'Gene order from {gene_list} ({len(source)} genes)')

    selected = source[start_idx:min(end_idx, len(source))]
    observed = set(o_genes)
    kept = [g for g in selected if g in observed]
    if len(kept) < len(selected):
        missing = [g for g in selected if g not in observed]
        print(f'  {len(missing)} of {len(selected)} not in the observed gene list, '
              f'dropped: {missing[:10]}{" ..." if len(missing) > 10 else ""}')

    if count_df is None:
        # Some samples ship no count_df.tsv; the slice order stands as-is.
        gene_names = kept
    else:
        # Keep only genes that have an entry in count_df, preserving count_df order
        # (this mirrors plot_comparison_downsampled_xenium.py).
        gene_names = count_df.loc[count_df['gene_name'].isin(kept), 'gene_name'].tolist()
        if len(gene_names) < len(kept):
            print(f'  {len(kept) - len(gene_names)} dropped for having no count_df entry')
    print(f"Number of genes being evaluated: {len(gene_names)}")
    return gene_names, buckets


def filter_predicted(gene_names, pred_prefs, methods, pred_is_super):
    """Drop genes any super-resolution method never predicted."""
    available = set(gene_names)
    for pref, method, super_res in zip(pred_prefs, methods, pred_is_super):
        if not super_res:
            continue  # spot-level counts are checked when the gene is loaded
        missing = {g for g in available
                   if not os.path.isfile(f'{pref}cnts-super/{g}.pickle')}
        if missing:
            print(f'  {len(missing)} gene(s) have no cnts-super pickle for {method}, '
                  f'dropped: {sorted(missing)[:10]}{" ..." if len(missing) > 10 else ""}')
            available -= missing
    kept = [g for g in gene_names if g in available]
    if len(kept) != len(gene_names):
        print(f'Number of genes after the prediction-availability check: {len(kept)}')
    return kept


def compute_metrics(args, output, mask, gene_names, gene_buckets, methods,
                    metrics_file, pred_is_super):
    """Score every prediction against the observed data, gene by gene."""
    true_pref = args.true_pref
    factor = args.factor

    he = img_reduce(load_image(f'{true_pref}he.jpg'), factor=factor)

    oTrue_locs, oTrue_row_indices = handle_locations(true_pref, factor=factor)
    oTrue_cnts = (load_tsv(f'{true_pref}cnts.tsv')).iloc[oTrue_row_indices, ] \
        if os.path.isfile(f'{true_pref}cnts.tsv') else None

    pred_locs = []
    pred_row_indices = []
    pred_cnts = []
    for pref, method, super_res in zip(args.pred_pref, methods, pred_is_super):
        print(f"Method {method}: {'cnts-super grid' if super_res else 'spot-level counts'} from {pref}")
        if super_res:
            pred_locs.append(None)
            pred_row_indices.append(None)
            pred_cnts.append(None)
        else:
            locs, row_indices = handle_locations(pref, factor=factor)
            pred_locs.append(locs)
            pred_row_indices.append(row_indices)
            pred_cnts.append((load_tsv(f'{pref}cnts.tsv')).iloc[row_indices, ]
                             if os.path.isfile(f'{pref}cnts.tsv') else None)

    wanted = resolve_metrics(args.metrics)
    paired = [m for m in PAIRED_METRICS if m in wanted]
    morans = [m for m in MORANS_METRICS if m in wanted]
    want_binary = any(m in wanted for m in METRIC_GROUPS['binary'])
    print(f'Computing: {paired + morans}')

    metrics_dict_df = {metric: pd.DataFrame(index=gene_names, columns=methods)
                       for metric in paired}
    for label in morans:
        metrics_dict_df[label] = pd.DataFrame(index=gene_names,
                                              columns=[TRUE_METHOD] + methods)

    for n, gn in enumerate(gene_names, start=1):
        print(f"[{n}/{len(gene_names)}] {gn}")
        bucket = gene_buckets.get(gn, 'custom')
        base_dir = f"{output}raw/{bucket}/"
        overlay_dir = f"{output}overlay/{bucket}/"
        os.makedirs(base_dir, exist_ok=True)
        os.makedirs(overlay_dir, exist_ok=True)

        oTrue = load_image_data(gn, true_pref, oTrue_locs, oTrue_row_indices,
                                mask, counts=oTrue_cnts).astype(np.float64)
        oTrue_mask = ~np.isnan(oTrue)

        for s, label in MORANS_SCALES.items():
            if label not in morans:
                continue
            pooled = oTrue if s == 1 else pool_matrix(oTrue, s, method='sum')
            metrics_dict_df[label].loc[gn, TRUE_METHOD] = fast_morans_i_with_nans(pooled)

        pred_imgs = []
        pred_dicts = []
        for i, method in enumerate(methods):
            if pred_is_super[i]:
                pred_i = load_pickle(f'{args.pred_pref[i]}cnts-super/{gn}.pickle')
                pred_i = np.where(mask, pred_i, np.nan)
            else:
                pred_i = load_image_data(gn, args.pred_pref[i], pred_locs[i],
                                         pred_row_indices[i], mask, counts=pred_cnts[i])
            pred_i = pred_i.astype(np.float64)
            pred_imgs.append(pred_i.copy())

            # Score the prediction only where the observed data actually has values.
            pred_i = np.where(oTrue_mask, pred_i, np.nan)
            pred_dict = calculate_selected(oTrue, pred_i, mask, args.all_spots, wanted)
            if want_binary:
                pred_dict.update(
                    calculate_binary_metrics(oTrue, pred_i, mask=mask, thresh=90))
            for s, label in MORANS_SCALES.items():
                if label not in morans:
                    continue
                masked = np.where(oTrue_mask, pred_i, np.nan)
                pooled = masked if s == 1 else pool_matrix(masked, s, method='sum')
                pred_dict[label] = fast_morans_i_with_nans(pooled)
            pred_dicts.append(pred_dict)

            for metric in paired + morans:
                metrics_dict_df[metric].loc[gn, method] = pred_dict[metric]

        if not args.skip_gene_plot:
            metrics_df = pd.DataFrame(columns=morans + paired,
                                      index=[TRUE_METHOD] + methods)
            for label in morans:
                metrics_df.loc[TRUE_METHOD, label] = metrics_dict_df[label].loc[gn, TRUE_METHOD]
            for i, method in enumerate(methods):
                metrics_df.loc[method] = [pred_dicts[i][k] for k in morans + paired]

            save_comparison_plot(he=he, oTrue=oTrue, pred_imgs=pred_imgs,
                                 pred_methods=methods, metrics_df=metrics_df,
                                 outname=base_dir + gn, gn=gn, overlay=False)
            if args.overlay:
                save_comparison_plot(he=he, oTrue=oTrue, pred_imgs=pred_imgs,
                                     pred_methods=methods, metrics_df=metrics_df,
                                     outname=overlay_dir + gn, gn=gn, overlay=True)

    if args.gene_names is None:
        save_pickle(metrics_dict_df, metrics_file)

    return metrics_dict_df


def main():
    args = get_args()
    assert len(args.pred_pref) == len(args.pred_method), \
        "--pred_pref and --pred_method must have the same number of entries"
    assert TRUE_METHOD not in args.pred_method, \
        f"'{TRUE_METHOD}' is reserved for the observed data and cannot name a prediction"
    assert len(set(args.pred_method)) == len(args.pred_method), \
        "--pred_method entries must be unique, they become the pickle column names"

    methods = list(args.pred_method)
    # Each prediction is either a super-resolution grid or spot-level counts.
    # Resolve this first so a bad prefix fails before anything slow happens.
    pred_is_super = [is_super_resolution(pref, method)
                     for pref, method in zip(args.pred_pref, methods)]

    mask = load_mask(args.mask)
    output = resolve_output(args)
    os.makedirs(output, exist_ok=True)

    count_path = f'{args.true_pref}count_df.tsv'
    if os.path.isfile(count_path):
        count_df = pd.read_csv(count_path, sep='\t')
        count_df['mean_expr'] = count_df['umi'] / count_df['freq']
        oumi_counts_df = count_df[['gene_name', 'umi']].set_index('gene_name')
    else:
        # Only supplies per-gene UMI annotation for the scatter plots; the
        # metrics themselves never use it.
        print(f'No {count_path}; continuing without per-gene UMI annotation')
        count_df = None
        oumi_counts_df = None

    metrics_file = f"{output}No.{args.start_idx}-No.{args.end_idx}_metrics_data.pickle"

    if args.gene_names is not None:
        o_genes = read_lines(f'{args.true_pref}gene-names.txt')
        gene_names = [g for g in args.gene_names if g in o_genes]
        missing = set(args.gene_names) - set(gene_names)
        if missing:
            print(f"Skipping genes absent from {args.true_pref}gene-names.txt: {sorted(missing)}")
        gene_names = filter_predicted(gene_names, args.pred_pref, methods, pred_is_super)
        bucket = args.cell_type if args.cell_type is not None else 'custom'
        gene_buckets = {g: bucket for g in gene_names}
        compute_metrics(args, output, mask, gene_names, gene_buckets, methods,
                        metrics_file, pred_is_super)
        return

    gene_names, gene_buckets = select_genes(args.true_pref, count_df,
                                            args.start_idx, args.end_idx,
                                            args.gene_list)
    gene_names = filter_predicted(gene_names, args.pred_pref, methods, pred_is_super)

    if os.path.exists(metrics_file) and not args.force:
        print(f"Metrics data file already exists: {metrics_file}. Loading it "
              f"(pass --force to recompute).")
        metrics_dict_df = load_pickle(metrics_file)
    else:
        metrics_dict_df = compute_metrics(args, output, mask, gene_names,
                                          gene_buckets, methods, metrics_file,
                                          pred_is_super)

    # Only the metrics this run actually computed are in the pickle.
    have = list(metrics_dict_df.keys())
    have_morans = [m for m in MORANS_METRICS if m in have]
    have_paired = [m for m in PAIRED_METRICS if m in have]

    plot_dir = f"{output}No.{args.start_idx}-No.{args.end_idx}/"
    os.makedirs(plot_dir, exist_ok=True)
    if have_morans:
        plot_comparison_boxplot(metrics_dict_df=metrics_dict_df,
                                metric_names=have_morans, output=plot_dir)
    if have_paired:
        plot_comparison_boxplot(metrics_dict_df=metrics_dict_df,
                                metric_names=have_paired, output=plot_dir)

    # Observed vs predicted Moran's I, one scatter per scale and method.
    for method in methods:
        for label in have_morans:
            plot_comparison_scatter(
                x=metrics_dict_df[label][TRUE_METHOD],
                y=metrics_dict_df[label][method],
                output=plot_dir,
                metric=label,
                x_label=TRUE_METHOD,
                y_label=method,
                gn_list=gene_names,
                umi=oumi_counts_df,
            )

    # Method against method, when more than one prediction is given.
    for metric in have_morans + have_paired:
        for left, right in combinations(methods, 2):
            plot_comparison_scatter(
                x=metrics_dict_df[metric][left],
                y=metrics_dict_df[metric][right],
                output=plot_dir,
                metric=metric,
                x_label=left,
                y_label=right,
                gn_list=gene_names,
                umi=oumi_counts_df,
            )


if __name__ == '__main__':
    main()
