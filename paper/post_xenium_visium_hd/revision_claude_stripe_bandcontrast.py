#!/usr/bin/env python
"""
Stripe artifact quantified by ANALYTIC band-contrast (robust replacement for the
Fourier-amplitude version, which mis-selected a harmonic).

The simulated stripe is a hard square wave along one axis with a KNOWN geometry
(preprocess_simulate_stripe_sparse_counts.py):
    band width  w = stripe_frac * (coord span)   [in original coords]
    high/low    is_high = floor((coord - cmin + phase*w) / w) % 2 == 0
So we assign every superpixel COLUMN to its high or low band exactly from the
known parameters (no FFT, no frequency/phase estimation, no harmonic leakage),
and measure, per gene and per map:

    contrast = (mean_high - mean_low) / (mean_high + mean_low)   over tissue cells

    truth    ~ 0    (biology is independent of the artificial bands)
    observed = full stripe  (100% reference)
    imputed  = residual stripe leaked into the prediction
    fraction retained = contrast_imputed / contrast_observed

Column band assignment uses representative original coord = superpixel_size*c
(the pipeline maps grid column c = x // superpixel_size), which is exact because
the band width (~69 px) is >> one superpixel (16 px).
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


def load_arr(p):
    with open(p, "rb") as f:
        return np.asarray(pickle.load(f), dtype=np.float32)


def band_contrast(M, hi, lo):
    """(mean_high - mean_low)/(mean_high+mean_low) over finite cells in each band."""
    fh = M[hi]; fh = fh[np.isfinite(fh)]
    fl = M[lo]; fl = fl[np.isfinite(fl)]
    if len(fh) < 5 or len(fl) < 5:
        return np.nan
    mh, ml = fh.mean(), fl.mean()
    if (mh + ml) <= 0:
        return np.nan
    return float((mh - ml) / (mh + ml))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth_dir", required=True)
    ap.add_argument("--observed_dir", required=True)
    ap.add_argument("--pred_root", required=True)
    ap.add_argument("--percentiles", nargs="+", type=int, default=[50, 70, 90])
    ap.add_argument("--emb_type", default="hipt_raw")
    ap.add_argument("--gene_names_file", required=True)
    ap.add_argument("--n_top", type=int, default=50)
    ap.add_argument("--mask", required=True)
    ap.add_argument("--locs", required=True, help="locs.tsv to get coord span/min for the bands")
    ap.add_argument("--stripe_frac", type=float, default=0.08)
    ap.add_argument("--stripe_phase", type=float, default=0.0)
    ap.add_argument("--axis", choices=["x", "y"], default="x")
    ap.add_argument("--superpixel_size", type=int, default=16)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    root = args.pred_root.rstrip("/") + "/"
    os.makedirs(args.out_dir, exist_ok=True)

    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    mask = np.array(Image.open(args.mask))
    mask = (mask[..., 0] if mask.ndim == 3 else mask) > 0
    H, W = mask.shape

    def pred_dir(P):
        return f"{root}exp1-p{P}_self_predict_{args.emb_type}/exp1-p{P}/cnts-super"

    avail_p = [P for P in args.percentiles if glob.glob(pred_dir(P) + "/*.pickle")]
    print(f"percentiles used: {avail_p}")

    genes = [g.strip() for g in open(args.gene_names_file) if g.strip()][:args.n_top]
    print(f"genes: {len(genes)}")

    # ---- analytic band assignment per grid line along the stripe axis ----
    locs = pd.read_csv(args.locs, sep="\t", index_col=0)
    coord = locs["x"].values if args.axis == "x" else locs["y"].values
    cmin, cmax = float(coord.min()), float(coord.max())
    w = args.stripe_frac * (cmax - cmin)
    n = W if args.axis == "x" else H
    idx = np.arange(n)
    coord_rep = args.superpixel_size * idx + args.superpixel_size / 2.0   # cell center orig coord
    sidx = np.floor((coord_rep - cmin + args.stripe_phase * w) / w).astype(int)
    is_high_line = (sidx % 2) == 0
    print(f"band width w={w:.0f} coord (~{w/args.superpixel_size:.1f}px grid), "
          f"period≈{2*w/args.superpixel_size:.1f}px, high lines={int(is_high_line.sum())}/{n}")

    if args.axis == "x":
        band_high = mask & np.broadcast_to(is_high_line[None, :], (H, W))
        band_low = mask & np.broadcast_to(~is_high_line[None, :], (H, W))
    else:
        band_high = mask & np.broadcast_to(is_high_line[:, None], (H, W))
        band_low = mask & np.broadcast_to(~is_high_line[:, None], (H, W))

    # ---- measure per source & gene ----
    rows = []

    def measure(source, path_fn):
        for g in genes:
            p = path_fn(g)
            if p is None or not os.path.exists(p):
                continue
            M = load_arr(p)
            hi = band_high & np.isfinite(M)
            lo = band_low & np.isfinite(M)
            rows.append(dict(gene=g, source=source, contrast=band_contrast(M, hi, lo)))

    measure("truth", lambda g: os.path.join(args.truth_dir, f"{g}.pickle"))
    measure("observed", lambda g: os.path.join(args.observed_dir, f"{g}.pickle"))
    for P in avail_p:
        measure(f"imputed_p{P}", lambda g, P=P: os.path.join(pred_dir(P), f"{g}.pickle"))
        print(f"  measured imputed p{P}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out_dir, "band_contrast_per_gene.csv"), index=False)

    order = ["truth", "observed"] + [f"imputed_p{P}" for P in avail_p]
    summ = []
    for s in order:
        v = df[df.source == s].contrast.dropna()
        summ.append(dict(source=s, n_genes=len(v),
                         mean_contrast=float(v.mean()), median_contrast=float(v.median())))
    summ_df = pd.DataFrame(summ)
    summ_df.to_csv(os.path.join(args.out_dir, "band_contrast_summary.csv"), index=False)
    print("\n=== band_contrast_summary ===")
    print(summ_df.to_string(index=False))

    # fraction of observed stripe retained, per gene
    piv = df.pivot_table(index="gene", columns="source", values="contrast")
    frac_rows = []
    for P in avail_p:
        col = f"imputed_p{P}"
        if col in piv and "observed" in piv:
            ok = piv["observed"] > 0.02          # observed stripe meaningfully present
            frac = (piv.loc[ok, col] / piv.loc[ok, "observed"]).clip(-0.5, 1.5)
            frac_rows.append(dict(percentile=P, n_genes=int(ok.sum()),
                                  mean_pct_retained=round(100 * float(frac.mean()), 1),
                                  median_pct_retained=round(100 * float(frac.median()), 1)))
    frac_df = pd.DataFrame(frac_rows)
    frac_df.to_csv(os.path.join(args.out_dir, "band_contrast_fraction_retained.csv"), index=False)
    print("\n=== fraction of observed stripe retained (imputed / observed) ===")
    print(frac_df.to_string(index=False))

    # ---- plots ----
    plt.figure(figsize=(1.3 * len(order) + 2, 5))
    data = [df[df.source == s].contrast.dropna().values for s in order]
    bp = plt.boxplot(data, positions=range(len(order)), widths=0.6, patch_artist=True, showfliers=False)
    for patch, s in zip(bp["boxes"], order):
        patch.set_facecolor("#F6C6AE" if s in ("truth",) else ("#8fd18f" if s == "observed" else "#A0DBFB"))
    plt.axhline(0, color="gray", lw=0.8)
    plt.xticks(range(len(order)), order, rotation=20)
    plt.ylabel("band contrast (high-low)/(high+low)")
    plt.title("Stripe band-contrast by source (analytic bands)")
    plt.grid(True, axis="y", color="#EBEBEB")
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "band_contrast_by_source.png"), dpi=200, bbox_inches="tight")
    plt.close()

    if len(frac_df):
        plt.figure(figsize=(6, 5))
        plt.plot(frac_df.percentile, frac_df.mean_pct_retained, "-o", label="mean")
        plt.plot(frac_df.percentile, frac_df.median_pct_retained, "-s", alpha=0.6, label="median")
        plt.axhline(0, color="green", ls="--", label="truth (no stripe)")
        plt.xlabel("UMI percentile filter")
        plt.ylabel("% of observed stripe retained in imputation")
        plt.title("Stripe removed by UMI filtering (band-contrast)")
        plt.grid(True, color="#EBEBEB"); plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(args.out_dir, "band_contrast_pct_retained_vs_percentile.png"),
                    dpi=200, bbox_inches="tight")
        plt.close()

    print(f"\nDONE -> {args.out_dir}")


if __name__ == "__main__":
    main()
