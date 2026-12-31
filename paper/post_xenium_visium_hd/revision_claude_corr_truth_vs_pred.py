#!/usr/bin/env python
"""
Per-gene expression correlation between the before-stripe TRUTH superpixel maps
and each UMI-percentile prediction.

For every gene and every percentile, correlation is computed over the superpixel
cells that are finite in BOTH truth and prediction (i.e. the measured cells),
optionally further restricted to a tissue mask.

Metrics per gene:
  * pearson        - Pearson r on raw counts vs predicted
  * pearson_log1p  - Pearson r on log1p(counts) vs log1p(pred)   (expression-scale robust)
  * spearman       - rank correlation (optional, --spearman)

Outputs (into --out_dir):
  per_gene_correlation.csv        long: gene, percentile, n, pearson, pearson_log1p, spearman
  pearson_by_gene_wide.csv        gene x percentile matrix of Pearson r
  summary_by_percentile.csv       mean/median per metric per percentile
  boxplot_pearson.png             per-gene Pearson distribution vs percentile
  boxplot_pearson_log1p.png
  mean_correlation_vs_percentile.png
"""

import os
import glob
import argparse
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_arr(path):
    with open(path, "rb") as f:
        return np.asarray(pickle.load(f), dtype=np.float32)


def pearson(a, b):
    if len(a) < 2:
        return np.nan
    sa, sb = a.std(), b.std()
    if sa == 0 or sb == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def spearman(a, b):
    from scipy.stats import rankdata
    if len(a) < 2:
        return np.nan
    return pearson(rankdata(a), rankdata(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth_dir", required=True,
                    help="dir of before-stripe <GENE>.pickle truth maps")
    ap.add_argument("--pred_root", required=True,
                    help="dataset dir containing exp1-p<P>_self_predict_<emb>/ folders")
    ap.add_argument("--percentiles", nargs="+", type=int, default=[30, 50, 70, 90])
    ap.add_argument("--emb_type", default="hipt_raw")
    ap.add_argument("--gene_names_file", default=None,
                    help="gene list; default = predict-gene-names.txt of first available percentile")
    ap.add_argument("--n_top", type=int, default=None, help="limit to first N genes")
    ap.add_argument("--mask", default=None, help="optional tissue mask png to intersect")
    ap.add_argument("--min_n", type=int, default=10, help="min shared cells for a valid r")
    ap.add_argument("--spearman", action="store_true", help="also compute Spearman (slower)")
    ap.add_argument("--relabund_pixel", action="store_true",
                    help="normalize each side to per-pixel relative abundance "
                         "(value / sum over the evaluated gene panel at that pixel) "
                         "before correlating, matching relabund_pixel in the pipeline.")
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    root = args.pred_root.rstrip("/") + "/"
    os.makedirs(args.out_dir, exist_ok=True)

    def pred_dir(P):
        return f"{root}exp1-p{P}_self_predict_{args.emb_type}/exp1-p{P}/cnts-super"

    # keep only percentiles that actually have predictions
    avail_p, missing_p = [], []
    for P in args.percentiles:
        if glob.glob(pred_dir(P) + "/*.pickle"):
            avail_p.append(P)
        else:
            missing_p.append(P)
    if missing_p:
        print(f"WARNING: no predictions found for percentiles {missing_p} -> skipped")
    if not avail_p:
        raise SystemExit("No prediction directories with pickles found.")
    print(f"percentiles used: {avail_p}")

    # gene list
    if args.gene_names_file:
        gn_file = args.gene_names_file
    else:
        gn_file = f"{root}exp1-p{avail_p[0]}_self_predict_{args.emb_type}/exp1-p{avail_p[0]}/predict-gene-names.txt"
    genes = [g.strip() for g in open(gn_file) if g.strip()]
    if args.n_top:
        genes = genes[:args.n_top]
    print(f"genes: {len(genes)} (from {gn_file})")

    # optional tissue mask
    mask_bool = None
    if args.mask:
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        mask_bool = np.array(Image.open(args.mask))
        if mask_bool.ndim == 3:
            mask_bool = mask_bool[..., 0]
        mask_bool = mask_bool > 0
        print(f"mask: {args.mask} -> {int(mask_bool.sum())} cells")

    EPS = 1e-8

    # grid shape (from mask if given, else from a sample truth pickle)
    if mask_bool is not None:
        H, W = mask_bool.shape
    else:
        _sample = next((os.path.join(args.truth_dir, f"{g}.pickle") for g in genes
                        if os.path.exists(os.path.join(args.truth_dir, f"{g}.pickle"))), None)
        if _sample is None:
            raise SystemExit("No truth pickles found to infer grid shape.")
        H, W = load_arr(_sample).shape

    def corr_rows(g, P, tv, pv):
        n = len(tv)
        if n < args.min_n:
            return dict(gene=g, percentile=P, n=n,
                        pearson=np.nan, pearson_log1p=np.nan, spearman=np.nan)
        return dict(
            gene=g, percentile=P, n=n,
            pearson=pearson(tv, pv),
            pearson_log1p=pearson(np.log1p(np.clip(tv, 0, None)),
                                  np.log1p(np.clip(pv, 0, None))),
            spearman=spearman(tv, pv) if args.spearman else np.nan,
        )

    rows = []
    n_skip_truth = 0

    if args.relabund_pixel:
        # --- cache truth, build per-pixel truth total over the evaluated panel ---
        truth_cache = {}
        for g in genes:
            tp = os.path.join(args.truth_dir, f"{g}.pickle")
            if os.path.exists(tp):
                truth_cache[g] = load_arr(tp)
            else:
                n_skip_truth += 1
        genes_ok = list(truth_cache)
        print(f"relabund_pixel: {len(genes_ok)} genes with truth; "
              f"denominator = per-pixel sum over these genes (each side)")
        ttot = np.zeros((H, W), dtype=np.float32)
        for g in genes_ok:
            ttot += np.nan_to_num(truth_cache[g])

        for P in avail_p:
            # cache this percentile's predictions, build its per-pixel total
            pred_cache, ptot = {}, np.zeros((H, W), dtype=np.float32)
            for g in genes_ok:
                pp = os.path.join(pred_dir(P), f"{g}.pickle")
                if os.path.exists(pp):
                    a = load_arr(pp)
                    pred_cache[g] = a
                    ptot += np.nan_to_num(np.clip(a, 0, None))
            for g in genes_ok:
                if g not in pred_cache:
                    continue
                t, p = truth_cache[g], pred_cache[g]
                m = np.isfinite(t) & np.isfinite(p)
                if mask_bool is not None:
                    m &= mask_bool
                tv = t[m] / (ttot[m] + EPS)
                pv = np.clip(p[m], 0, None) / (ptot[m] + EPS)
                rows.append(corr_rows(g, P, tv, pv))
            del pred_cache
            print(f"  percentile p{P} done", flush=True)
    else:
        for gi, g in enumerate(genes):
            tpath = os.path.join(args.truth_dir, f"{g}.pickle")
            if not os.path.exists(tpath):
                n_skip_truth += 1
                continue
            t = load_arr(tpath)
            finite_t = np.isfinite(t)

            for P in avail_p:
                ppath = os.path.join(pred_dir(P), f"{g}.pickle")
                if not os.path.exists(ppath):
                    continue
                p = load_arr(ppath)
                m = finite_t & np.isfinite(p)
                if mask_bool is not None:
                    m &= mask_bool
                rows.append(corr_rows(g, P, t[m], p[m]))

            if (gi + 1) % 500 == 0:
                print(f"  {gi + 1}/{len(genes)} genes processed", flush=True)

    if n_skip_truth:
        print(f"NOTE: {n_skip_truth} genes had no truth pickle and were skipped")

    df = pd.DataFrame(rows)
    long_path = os.path.join(args.out_dir, "per_gene_correlation.csv")
    df.to_csv(long_path, index=False)

    # wide Pearson matrix
    wide = df.pivot(index="gene", columns="percentile", values="pearson")
    wide.columns = [f"pearson_p{c}" for c in wide.columns]
    wide.to_csv(os.path.join(args.out_dir, "pearson_by_gene_wide.csv"))

    # summary
    metrics = ["pearson", "pearson_log1p"] + (["spearman"] if args.spearman else [])
    summ = []
    for P in avail_p:
        sub = df[df["percentile"] == P]
        row = {"percentile": P, "n_genes": int(sub["pearson"].notna().sum())}
        for mkey in metrics:
            row[f"mean_{mkey}"] = float(sub[mkey].mean())
            row[f"median_{mkey}"] = float(sub[mkey].median())
        summ.append(row)
    summ_df = pd.DataFrame(summ)
    summ_df.to_csv(os.path.join(args.out_dir, "summary_by_percentile.csv"), index=False)
    print("\n=== summary_by_percentile ===")
    print(summ_df.to_string(index=False))

    # ---- plots ----
    def boxplot(metric, fname, title):
        data = [df[df["percentile"] == P][metric].dropna().values for P in avail_p]
        plt.figure(figsize=(1.4 * len(avail_p) + 2, 5))
        bp = plt.boxplot(data, positions=range(len(avail_p)), widths=0.6,
                         patch_artist=True, showfliers=False)
        for patch in bp["boxes"]:
            patch.set_facecolor("#A0DBFB")
            patch.set_edgecolor("black")
        for med in bp["medians"]:
            med.set_color("black")
        rng = np.random.default_rng(0)
        for i, d in enumerate(data):
            plt.scatter(i + rng.normal(0, 0.06, size=len(d)), d,
                        s=4, alpha=0.35, color="#09769F", zorder=3)
        plt.xticks(range(len(avail_p)), [f"p{P}" for P in avail_p])
        plt.ylabel(metric)
        plt.xlabel("UMI percentile filter (higher = more filtered)")
        plt.title(title)
        plt.grid(True, axis="y", color="#EBEBEB")
        plt.tight_layout()
        plt.savefig(os.path.join(args.out_dir, fname), dpi=200, bbox_inches="tight")
        plt.close()

    boxplot("pearson", "boxplot_pearson.png",
            "Per-gene Pearson: truth vs prediction")
    boxplot("pearson_log1p", "boxplot_pearson_log1p.png",
            "Per-gene Pearson (log1p): truth vs prediction")
    if args.spearman:
        boxplot("spearman", "boxplot_spearman.png",
                "Per-gene Spearman: truth vs prediction")

    # mean/median vs percentile line
    plt.figure(figsize=(6, 5))
    for mkey, style in [("pearson", "-o"), ("pearson_log1p", "-s")]:
        means = [df[df["percentile"] == P][mkey].mean() for P in avail_p]
        meds = [df[df["percentile"] == P][mkey].median() for P in avail_p]
        plt.plot(avail_p, means, style, label=f"mean {mkey}")
        plt.plot(avail_p, meds, style, alpha=0.5, label=f"median {mkey}")
    plt.xlabel("UMI percentile filter")
    plt.ylabel("correlation (truth vs prediction)")
    plt.title("Correlation vs UMI percentile threshold")
    plt.grid(True, color="#EBEBEB")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "mean_correlation_vs_percentile.png"),
                dpi=200, bbox_inches="tight")
    plt.close()

    print(f"\nDONE. Results written to: {args.out_dir}")


if __name__ == "__main__":
    main()
