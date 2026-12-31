#!/usr/bin/env python
"""
Quantify the STRIPE artifact directly in superpixel maps (truth / observed /
imputed), which per-gene Pearson does not capture.

The stripe is a periodic modulation along one axis. We:
  1. auto-detect the stripe axis + integer frequency k* from a reference map
     that carries the raw stripe (default: the striped observed UMI map),
     searching the mid-frequency band (period ~ [min,max] px) so the large-scale
     tissue gradient (very low k) is ignored.
  2. for every source and gene, take the 1-D profile along the stripe axis
     (nanmean over the other axis within the tissue mask), and report the
     relative Fourier amplitude at k*:
         stripe_amp = 2*|F[k*]| / N / (mean profile)
     truth ~ 0 (no artifact); observed large; imputed = residual leaked stripe.

Outputs (into --out_dir):
  stripe_amplitude_per_gene.csv     gene, source, stripe_amp
  stripe_amplitude_summary.csv      mean/median stripe_amp per source
  stripe_amplitude_vs_percentile.png
  detected_stripe_profile.png       reference profile + detected period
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


def axis_profile(m, mask, axis):
    """mean over the non-profile axis within mask. axis='x' -> profile length W."""
    mm = np.where(mask, m, np.nan)
    if axis == "x":                       # vary along columns -> average over rows (axis0)
        return np.nanmean(mm, axis=0)
    else:                                 # vary along rows -> average over cols (axis1)
        return np.nanmean(mm, axis=1)


def stripe_amp_at(profile, k, ref_phasor=None):
    """Relative stripe amplitude at integer freq k of a 1-D profile (NaNs -> mean-filled).

    ref_phasor=None -> unsigned |F[k]| magnitude (used for detection).
    ref_phasor=unit complex -> PHASE-LOCKED projection onto the reference stripe phase:
        random-phase noise averages to ~0, only the real (phase-aligned) stripe registers,
        so a stripe-free map (truth) gives ~0 instead of a noise floor.
    """
    p = profile.copy()
    good = np.isfinite(p)
    if good.sum() < 8:
        return np.nan
    mu = p[good].mean()
    p[~good] = mu
    if mu <= 0:
        return np.nan
    F = np.fft.rfft(p - p.mean())
    if k >= len(F):
        return np.nan
    if ref_phasor is None:
        return float(2.0 * np.abs(F[k]) / len(p) / mu)
    return float(2.0 * np.real(F[k] * np.conj(ref_phasor)) / len(p) / mu)


def detect_stripe(ref, mask, min_period, max_period):
    """return (axis, k, period, relamp) of strongest mid-band peak across x and y."""
    best = None
    for axis in ("x", "y"):
        prof = axis_profile(ref, mask, axis)
        p = prof.copy(); good = np.isfinite(p)
        p[~good] = p[good].mean()
        N = len(p)
        F = np.abs(np.fft.rfft(p - p.mean()))
        kmin = max(3, int(np.ceil(N / max_period)))
        kmax = min(len(F) - 1, int(np.floor(N / min_period)))
        for k in range(kmin, kmax + 1):
            amp = stripe_amp_at(prof, k)
            if amp is None or not np.isfinite(amp):
                continue
            if best is None or amp > best[3]:
                best = (axis, k, N / k, amp)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth_dir", required=True)
    ap.add_argument("--pred_root", required=True)
    ap.add_argument("--percentiles", nargs="+", type=int, default=[50, 70, 90])
    ap.add_argument("--emb_type", default="hipt_raw")
    ap.add_argument("--gene_names_file", default=None)
    ap.add_argument("--n_top", type=int, default=None)
    ap.add_argument("--mask", required=True)
    ap.add_argument("--ref_umi", default=None,
                    help="striped observed UMI map (umi_matrix_small.pickle) used to "
                         "detect the stripe axis/frequency. If omitted, detect from the "
                         "lowest-percentile imputed mean profile.")
    ap.add_argument("--ref_mode", choices=["observed", "ratio"], default="ratio",
                    help="'ratio' divides observed UMI by the summed truth panel to isolate "
                         "the PURE stripe p_i (biology removed) for phase-locking; "
                         "'observed' uses the raw striped UMI (phase contaminated by biology).")
    ap.add_argument("--observed_dir", default=None,
                    help="dir of striped-observed per-gene maps (100%% stripe reference). "
                         "If given, residual stripe is also reported as a fraction of the "
                         "observed stripe amplitude per gene.")
    ap.add_argument("--axis", choices=["auto", "x", "y"], default="auto")
    ap.add_argument("--k", type=int, default=None, help="force stripe frequency k")
    ap.add_argument("--min_period", type=float, default=20.0)
    ap.add_argument("--max_period", type=float, default=120.0)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    root = args.pred_root.rstrip("/") + "/"
    os.makedirs(args.out_dir, exist_ok=True)

    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    mask = np.array(Image.open(args.mask))
    mask = (mask[..., 0] if mask.ndim == 3 else mask) > 0
    H, W = mask.shape
    print(f"mask {mask.shape} -> {int(mask.sum())} tissue cells")

    def pred_dir(P):
        return f"{root}exp1-p{P}_self_predict_{args.emb_type}/exp1-p{P}/cnts-super"

    avail_p = [P for P in args.percentiles if glob.glob(pred_dir(P) + "/*.pickle")]
    print(f"percentiles used: {avail_p}")

    if args.gene_names_file:
        gn_file = args.gene_names_file
    else:
        gn_file = f"{root}exp1-p{avail_p[0]}_self_predict_{args.emb_type}/exp1-p{avail_p[0]}/predict-gene-names.txt"
    genes = [g.strip() for g in open(gn_file) if g.strip()]
    if args.n_top:
        genes = genes[:args.n_top]
    print(f"genes: {len(genes)}")

    # ---- detect stripe axis/frequency ----
    if args.ref_umi and args.ref_mode == "ratio":
        # pure stripe p_i = observed UMI / summed truth panel (biology divided out)
        obs = load_arr(args.ref_umi)
        tsum = np.zeros((H, W), np.float32); nt = 0
        for g in genes:
            tp = os.path.join(args.truth_dir, f"{g}.pickle")
            if os.path.exists(tp):
                tsum += np.nan_to_num(load_arr(tp)); nt += 1
        ref = np.full((H, W), np.nan, np.float32)
        good = np.isfinite(obs) & (tsum > 0)
        ref[good] = obs[good] / tsum[good]
        print(f"reference = observed/truth ratio (pure stripe), from {nt} truth genes, "
              f"{int(good.sum())} cells")
    elif args.ref_umi:
        ref = load_arr(args.ref_umi)
        print("reference = observed striped UMI (biology-contaminated phase)")
    else:
        # mean of first available percentile imputed over the gene panel
        acc = np.zeros((H, W), np.float32); n = 0
        for g in genes:
            pp = os.path.join(pred_dir(avail_p[0]), f"{g}.pickle")
            if os.path.exists(pp):
                acc += np.nan_to_num(np.clip(load_arr(pp), 0, None)); n += 1
        ref = acc / max(n, 1)

    if args.axis != "auto" and args.k:
        axis, k = args.axis, args.k
        period = (W if axis == "x" else H) / k
        relamp = stripe_amp_at(axis_profile(ref, mask, axis), k)
    else:
        axis, k, period, relamp = detect_stripe(ref, mask, args.min_period, args.max_period)
    print(f"detected stripe: axis={axis}, k={k}, period≈{period:.1f}px, ref relamp={relamp:.4f}")

    # reference stripe phasor at k (unit complex) -> phase-lock all measurements to it
    ref_prof = axis_profile(ref, mask, axis)
    rp = ref_prof.copy(); rp[~np.isfinite(rp)] = rp[np.isfinite(rp)].mean()
    Fk = np.fft.rfft(rp - rp.mean())[k]
    ref_phasor = Fk / (np.abs(Fk) + 1e-12)
    print(f"phase-locking to observed stripe phase at k={k}")

    # reference profile plot
    prof = axis_profile(ref, mask, axis)
    plt.figure(figsize=(9, 3))
    plt.plot(prof)
    plt.title(f"reference stripe profile (axis={axis}, k={k}, period≈{period:.1f}px)")
    plt.xlabel(f"{axis} index"); plt.ylabel("mean UMI")
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "detected_stripe_profile.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # ---- measure stripe amplitude per source & gene ----
    rows = []

    def measure(source, arr_dir_fn):
        for g in genes:
            p = arr_dir_fn(g)
            if p is None:
                continue
            amp = stripe_amp_at(axis_profile(p, mask, axis), k, ref_phasor=ref_phasor)
            rows.append(dict(gene=g, source=source, stripe_amp=amp))

    # truth
    measure("truth", lambda g: (load_arr(os.path.join(args.truth_dir, f"{g}.pickle"))
                                 if os.path.exists(os.path.join(args.truth_dir, f"{g}.pickle")) else None))
    # observed striped data (100% stripe reference)
    if args.observed_dir:
        measure("observed", lambda g: (load_arr(os.path.join(args.observed_dir, f"{g}.pickle"))
                                        if os.path.exists(os.path.join(args.observed_dir, f"{g}.pickle")) else None))
        print("  measured observed (100% stripe)", flush=True)
    # imputed per percentile
    for P in avail_p:
        measure(f"imputed_p{P}", lambda g, P=P: (load_arr(os.path.join(pred_dir(P), f"{g}.pickle"))
                                                 if os.path.exists(os.path.join(pred_dir(P), f"{g}.pickle")) else None))
        print(f"  measured imputed p{P}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out_dir, "stripe_amplitude_per_gene.csv"), index=False)

    order = ["truth"] + (["observed"] if args.observed_dir else []) + [f"imputed_p{P}" for P in avail_p]
    summ = []
    for s in order:
        v = df[df.source == s].stripe_amp.dropna()
        summ.append(dict(source=s, n_genes=len(v),
                         mean_stripe_amp=float(v.mean()), median_stripe_amp=float(v.median())))
    summ_df = pd.DataFrame(summ)
    summ_df.to_csv(os.path.join(args.out_dir, "stripe_amplitude_summary.csv"), index=False)
    print("\n=== stripe_amplitude_summary ===")
    print(summ_df.to_string(index=False))

    # ---- residual stripe as a FRACTION of the observed (100%) stripe, per gene ----
    frac_summ = None
    if args.observed_dir:
        piv = df.pivot_table(index="gene", columns="source", values="stripe_amp")
        frac_rows = []
        for P in avail_p:
            col = f"imputed_p{P}"
            if col in piv and "observed" in piv:
                # only where observed stripe is meaningfully positive
                ok = piv["observed"] > 1e-3
                frac = (piv.loc[ok, col] / piv.loc[ok, "observed"]).clip(-1, 2)
                frac_rows.append(dict(percentile=P, n_genes=int(ok.sum()),
                                      mean_frac_retained=float(frac.mean()),
                                      median_frac_retained=float(frac.median())))
        frac_summ = pd.DataFrame(frac_rows)
        frac_summ.to_csv(os.path.join(args.out_dir, "stripe_fraction_retained.csv"), index=False)
        print("\n=== stripe_fraction_retained (imputed / observed) ===")
        print(frac_summ.to_string(index=False))

    # ---- plots ----
    # boxplot per source
    plt.figure(figsize=(1.3 * len(order) + 2, 5))
    data = [df[df.source == s].stripe_amp.dropna().values for s in order]
    bp = plt.boxplot(data, positions=range(len(order)), widths=0.6, patch_artist=True, showfliers=False)
    for patch, s in zip(bp["boxes"], order):
        patch.set_facecolor("#F6C6AE" if s == "truth" else "#A0DBFB")
    plt.xticks(range(len(order)), order, rotation=20)
    plt.ylabel(f"stripe amplitude (rel. Fourier @ k={k})")
    plt.title("Residual stripe amplitude by source")
    plt.grid(True, axis="y", color="#EBEBEB")
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "stripe_amplitude_by_source.png"), dpi=200, bbox_inches="tight")
    plt.close()

    # line: imputed stripe amp vs percentile, truth as reference
    plt.figure(figsize=(6, 5))
    means = [df[df.source == f"imputed_p{P}"].stripe_amp.mean() for P in avail_p]
    meds = [df[df.source == f"imputed_p{P}"].stripe_amp.median() for P in avail_p]
    plt.plot(avail_p, means, "-o", label="imputed mean")
    plt.plot(avail_p, meds, "-s", alpha=0.6, label="imputed median")
    tmean = df[df.source == "truth"].stripe_amp.mean()
    plt.axhline(tmean, color="green", ls="--", label=f"truth mean ({tmean:.3f})")
    plt.xlabel("UMI percentile filter")
    plt.ylabel(f"stripe amplitude (rel. Fourier @ k={k})")
    plt.title("Residual stripe in imputed vs UMI percentile")
    plt.grid(True, color="#EBEBEB"); plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "stripe_amplitude_vs_percentile.png"), dpi=200, bbox_inches="tight")
    plt.close()

    # % of observed stripe retained in the imputation vs percentile
    if frac_summ is not None and len(frac_summ):
        plt.figure(figsize=(6, 5))
        plt.plot(frac_summ.percentile, 100 * frac_summ.mean_frac_retained, "-o", label="mean")
        plt.plot(frac_summ.percentile, 100 * frac_summ.median_frac_retained, "-s", alpha=0.6, label="median")
        plt.axhline(0, color="green", ls="--", label="truth (no stripe)")
        plt.xlabel("UMI percentile filter")
        plt.ylabel("% of observed stripe retained in imputation")
        plt.title("Stripe removed by UMI filtering")
        plt.grid(True, color="#EBEBEB"); plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(args.out_dir, "stripe_pct_retained_vs_percentile.png"), dpi=200, bbox_inches="tight")
        plt.close()

    print(f"\nDONE. Results in: {args.out_dir}")


if __name__ == "__main__":
    main()
