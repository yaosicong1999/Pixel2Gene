#!/usr/bin/env python
"""
Sensitivity analysis: how much does a FULL-STRENGTH stripe actually cost in
per-gene Pearson correlation?

Rationale: the rebuttal claims global correlation is insensitive to the stripe
artifact. This quantifies that claim directly by applying the *measured* stripe
to the ground truth itself and re-correlating against the unmodified truth.

  corr_pure_stripe  = corr( truth , truth x stripe(x) )
        deterministic stripe only, no sampling noise -> isolates the stripe's
        effect on Pearson. If this stays ~1, Pearson cannot see the stripe.

  corr_observed     = corr( truth , observed )
        real striped data (stripe + binomial down-sampling noise), for context.

The stripe multiplier is the column-mean of the empirical ratio
(observed UMI / summed truth panel), normalized to mean 1 - i.e. the real,
measured stripe shape, not a synthetic one.
"""

import os
import argparse
import pickle
import numpy as np
import pandas as pd


def load_arr(p):
    with open(p, "rb") as f:
        return np.asarray(pickle.load(f), dtype=np.float32)


def pearson(a, b):
    if len(a) < 2:
        return np.nan
    sa, sb = a.std(), b.std()
    if sa == 0 or sb == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth_dir", required=True)
    ap.add_argument("--observed_dir", required=True)
    ap.add_argument("--ref_umi", required=True, help="striped observed UMI map")
    ap.add_argument("--gene_names_file", required=True)
    ap.add_argument("--n_top", type=int, default=50)
    ap.add_argument("--mask", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    mask = np.array(Image.open(args.mask))
    mask = (mask[..., 0] if mask.ndim == 3 else mask) > 0
    H, W = mask.shape

    genes = [g.strip() for g in open(args.gene_names_file) if g.strip()][:args.n_top]
    print(f"genes: {len(genes)}")

    # ---- measured stripe multiplier: column-mean of observed/truth ratio ----
    obs_umi = load_arr(args.ref_umi)
    tsum = np.zeros((H, W), np.float32)
    for g in genes:
        tp = os.path.join(args.truth_dir, f"{g}.pickle")
        if os.path.exists(tp):
            tsum += np.nan_to_num(load_arr(tp))
    ratio = np.full((H, W), np.nan, np.float32)
    good = np.isfinite(obs_umi) & (tsum > 0) & mask
    ratio[good] = obs_umi[good] / tsum[good]

    prof = np.nanmean(ratio, axis=0)                    # length W, varies along x
    prof[~np.isfinite(prof)] = np.nanmean(prof)
    mult = prof / prof.mean()                           # normalize to mean 1
    print(f"stripe multiplier: min={mult.min():.3f} max={mult.max():.3f} "
          f"peak-to-trough={mult.max()-mult.min():.3f}")

    rows = []
    for g in genes:
        tp = os.path.join(args.truth_dir, f"{g}.pickle")
        op = os.path.join(args.observed_dir, f"{g}.pickle")
        if not os.path.exists(tp):
            continue
        t = load_arr(tp)
        m = np.isfinite(t) & mask
        if m.sum() < 10:
            continue
        t_striped = t * mult[None, :]                   # apply measured stripe along x

        r_pure = pearson(t[m], t_striped[m])

        r_obs = np.nan
        if os.path.exists(op):
            o = load_arr(op)
            mo = m & np.isfinite(o)
            if mo.sum() >= 10:
                r_obs = pearson(t[mo], o[mo])

        rows.append(dict(gene=g, n=int(m.sum()),
                         corr_pure_stripe=r_pure, corr_observed=r_obs))

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out_dir, "stripe_correlation_sensitivity_per_gene.csv"), index=False)

    summ = dict(
        n_genes=len(df),
        mean_corr_pure_stripe=float(df.corr_pure_stripe.mean()),
        median_corr_pure_stripe=float(df.corr_pure_stripe.median()),
        min_corr_pure_stripe=float(df.corr_pure_stripe.min()),
        mean_corr_observed=float(df.corr_observed.mean()),
        median_corr_observed=float(df.corr_observed.median()),
    )
    pd.DataFrame([summ]).to_csv(
        os.path.join(args.out_dir, "stripe_correlation_sensitivity_summary.csv"), index=False)

    print("\n=== stripe correlation sensitivity ===")
    for k, v in summ.items():
        print(f"{k}: {v}")
    print("\nInterpretation: corr(truth, truth x full stripe) close to 1.0 means a "
          "full-strength stripe costs almost no Pearson -> the metric cannot detect it.")
    print(f"\nDONE -> {args.out_dir}")


if __name__ == "__main__":
    main()
