import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  
import matplotlib.pyplot as plt
import seaborn as sns

from utils import load_mask, load_pickle, save_image
from repro_config import cfg, pin_threads


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("pref", type=str)
    parser.add_argument("--labels", type=str, default=None)
    parser.add_argument("--umi", type=str, default=None)
    parser.add_argument("--mask", type=str, default=None)
    parser.add_argument("--umi_percentile", type=float, default=30)
    parser.add_argument("--out_prefix", type=str, default=None)
    parser.add_argument("--plot_umi", action="store_true", help="Plot UMI distribution per cluster")
    parser.add_argument("--percentile_method", default=cfg("QC_PERCENTILE_METHOD"),
                        help="numpy.percentile method (repro_config.sh QC_PERCENTILE_METHOD)")
    parser.add_argument("--out_mask", default=None, help="keep mask path (default: <out_prefix>_mask.png)")
    parser.add_argument("--out_drop_mask", default=None, help="drop mask path (default: <out_prefix>_drop_mask.png)")
    return parser.parse_args()


def make_info_df(mask, labels, umi):
    """
    Build dataframe with y, x, label, umi for pixels inside mask.
    Assumes umi is H x W matrix OR dataframe/series already aligned by y,x is not used here.
    """
    ys, xs = np.where(mask)

    df = pd.DataFrame({
        "y": ys,
        "x": xs,
        "labels": labels[ys, xs],
        "umi": umi[ys, xs],
    })

    df = df[df["labels"] != -1].copy()
    return df


def clusterwise_umi_filter(
    df,
    shape,
    umi_percentile=30,
    plot_umi=False,
    out_prefix=None,
    percentile_method="linear",
):
    mask_keep = np.zeros(shape, dtype=bool)
    mask_drop = np.zeros(shape, dtype=bool)

    summary = []

    for cl in sorted(df["labels"].unique()):
        df_cl = df[df["labels"] == cl].copy()

        umi = df_cl["umi"].values
        ys = df_cl["y"].values.astype(int)
        xs = df_cl["x"].values.astype(int)

        nonzero = umi > 0

        if nonzero.sum() == 0:
            keep = np.zeros(len(df_cl), dtype=bool)
            threshold = np.nan
        else:
            threshold = np.percentile(umi[nonzero], umi_percentile, method=percentile_method)
            keep = umi > threshold

        drop = ~keep

        mask_keep[ys[keep], xs[keep]] = True
        mask_drop[ys[drop], xs[drop]] = True

        summary.append({
            "cluster": cl,
            "n_total": len(df_cl),
            "n_nonzero": int(nonzero.sum()),
            "umi_percentile": umi_percentile,
            "umi_threshold": threshold,
            "n_keep": int(keep.sum()),
            "n_drop": int(drop.sum()),
            "mean_umi_total": float(np.mean(umi)) if len(umi) else np.nan,
            "mean_umi_keep": float(np.mean(umi[keep])) if keep.sum() else np.nan,
            "mean_umi_drop": float(np.mean(umi[drop])) if drop.sum() else np.nan,
        })

        print(
            f"Cluster {cl}: total={len(df_cl)}, "
            f"threshold={threshold}, keep={keep.sum()}, drop={drop.sum()}"
        )
        
                # -----------------------------
        # Plot UMI distribution
        # -----------------------------
        if plot_umi:
            plt.figure(figsize=(5, 4))

            if nonzero.sum() > 0:
                sns.histplot(
                    umi[nonzero],
                    bins=100,
                    kde=True,
                    stat="density"
                )
                if not np.isnan(threshold):
                    plt.axvline(
                        threshold,
                        color="red",
                        linestyle="--",
                        label=f"thr={threshold:.2f}"
                    )
            else:
                plt.text(0.5, 0.5, "All zero UMI", ha="center", va="center")

            plt.title(f"Cluster {cl} UMI distribution")
            plt.xlabel("UMI")
            plt.ylabel("Density")
            plt.legend()

            out_path = f"{out_prefix}_umi_cluster_{cl}.png"
            plt.savefig(out_path, dpi=200, bbox_inches="tight")
            plt.close()

    summary_df = pd.DataFrame(summary)

    return mask_keep, mask_drop, summary_df


def main():
    args = get_args()
    pin_threads()   # after all imports: thread pools of this process = repro_config.sh (logged)
    pref = args.pref

    labels_path = args.labels
    if labels_path is None:
        labels_path = f"{pref}cluster_locs_hs_fit_predict_all/labels_all.pickle"

    umi_path = args.umi
    if umi_path is None:
        umi_path = f"{pref}umi_matrix_small.pickle"

    mask_path = args.mask
    if mask_path is None:
        mask_path = f"{pref}mask-small-locs_hs.png"

    out_prefix = args.out_prefix
    if out_prefix is None:
        out_prefix = f"{pref}exp1_baseline"

    print("Loading mask:", mask_path)
    mask = load_mask(mask_path) > 0

    print("Loading labels:", labels_path)
    labels = load_pickle(labels_path)

    print("Loading UMI:", umi_path)
    umi = load_pickle(umi_path)

    if isinstance(umi, pd.Series):
        raise ValueError(
            "This script expects UMI as an H x W matrix. "
            "Your umi.pickle may be a vector/Series. Convert it to matrix first."
        )

    umi = np.asarray(umi)

    assert labels.shape == mask.shape, (
        f"labels shape {labels.shape} != mask shape {mask.shape}"
    )
    assert umi.shape == mask.shape, (
        f"umi shape {umi.shape} != mask shape {mask.shape}"
    )

    print("Building info dataframe...")
    df = make_info_df(mask, labels, umi)

    print("Number of candidate pixels:", len(df))

    mask_keep, mask_drop, summary_df = clusterwise_umi_filter(
        df,
        shape=mask.shape,
        umi_percentile=args.umi_percentile,
        plot_umi=args.plot_umi,
        out_prefix=out_prefix,
        percentile_method=args.percentile_method,
    )

    out_mask = args.out_mask or f"{out_prefix}_mask.png"
    out_drop = args.out_drop_mask or f"{out_prefix}_drop_mask.png"
    save_image(mask_keep.astype(np.uint8) * 255, out_mask)
    save_image(mask_drop.astype(np.uint8) * 255, out_drop)

    summary_path = f"{out_prefix}_per_cluster_counts.csv"
    summary_df.to_csv(summary_path, index=False)

    print("Saved:")
    print(out_mask)
    print(out_drop)
    print(summary_path)

    print("Final keep pixels:", int(mask_keep.sum()))
    print("Final drop pixels:", int(mask_drop.sum()))


if __name__ == "__main__":
    main()