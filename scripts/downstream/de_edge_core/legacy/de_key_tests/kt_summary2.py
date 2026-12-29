#!/usr/bin/env python
"""Phase-2 T1-T3 summary for one sample, from the recomputed float64 per-partition files (tasks npz).

Same definitions as kt_summary.py (phase 1). Differences: all values come from the recomputed float64 files
(phase 1 read the stored float32 de_null values for T1/T2; both gave identical counts and k for every
partition / gene, phase1/check_stored_vs_recomputed.tsv). Phase-1 and phase-2 partitions of the same setting
are pooled; seeds must be unique.
"""
import os, sys, glob, time, json, argparse
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_kt as K
import kt_summary as S1
M = K.M


def settings_for(sample):
    P1 = os.path.join(K.OUT, "tasks"); P2 = os.path.join(K.SAMPLES[sample]["out"], "tasks")
    if sample == "P11":
        return os.path.join(P1, "real.npz"), {
            "grf_ell27": [f"{P1}/grf_ell27_seeds*.npz", f"{P2}/grf_ell27_seeds*.npz"],
            "grf_ell16": [f"{P1}/grf_ell16_seeds*.npz"],
            "grf_ell32": [f"{P1}/grf_ell32_seeds*.npz", f"{P2}/grf_ell32_seeds*.npz"],
            "grf_ell64": [f"{P1}/grf_ell64_seeds*.npz", f"{P2}/grf_ell64_seeds*.npz"],
            "unit_shuffle": [f"{P1}/unit_shuffle_seeds0-500.npz"]}
    ell = json.load(open(os.path.join(K.SAMPLES[sample]["out"], "calibration", "ell_star.json")))["ell_star"]
    return os.path.join(P2, "real.npz"), {f"grf_ell{ell:g}": [f"{P2}/grf_ell{ell:g}_seeds*.npz"],
                                          "unit_shuffle": [f"{P2}/unit_shuffle_seeds0-500.npz"]}


def load(globs):
    keys = ["lfc_obs", "q_obs", "lfc_enh", "q_enh", "lfc_A", "lfc_B", "seeds", "sec", "n_edge_units", "n_core_units"]
    acc = {k: [] for k in keys}; extra = {"interface": [], "real_edge_overlap": []}; files = []
    for g in globs:
        for f in sorted(glob.glob(g)):
            P = np.load(f); files.append(f)
            for k in keys: acc[k].append(P[k])
            for k in extra: extra[k].append(P[k] if k in P.files else np.full(P["seeds"].size, np.nan))
    out = {k: np.concatenate(v) for k, v in {**acc, **extra}.items()}
    o = np.argsort(out["seeds"]); out = {k: v[o] for k, v in out.items()}
    assert np.unique(out["seeds"]).size == out["seeds"].size, "duplicate seeds"
    return out, files


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--sample", required=True); a = ap.parse_args()
    od = os.path.join(K.SAMPLES[a.sample]["out"], "summary"); os.makedirs(od, exist_ok=True); t0 = time.time()
    real_path, sets = settings_for(a.sample)
    R = np.load(real_path); genes = list(R["genes"]); G = len(genes)
    real = {k: R[k][0] for k in ["lfc_obs", "q_obs", "lfc_enh", "q_enh", "lfc_A", "lfc_B"]}
    t1_rows, t1_rep, t2_rows, t2_gene, t3_rows, t3_rep, comp = [], [], [], [], [], [], []
    rc = {r: (int(S1.counts(real["lfc_obs"], real["q_obs"], r)), int(S1.counts(real["lfc_enh"], real["q_enh"], r))) for r in K.RULES}

    def t3(d, idx=None):
        x, y, xa, xb = d["lfc_obs"], d["lfc_enh"], d["lfc_A"], d["lfc_B"]
        if idx is not None: x, y, xa, xb = x[idx], y[idx], xa[idx], xb[idx]
        return K.retention(x, y, xa, xb)
    t3_real = {"all": t3(real), "top100": t3(real, np.argsort(-np.abs(real["lfc_obs"]), kind="stable")[:K.TOPN])}
    pd.DataFrame([dict(sample=a.sample, rule=r, N_meas=m, N_enh=e, D=e - m, D_rel=(e - m) / (e + m + 1)) for r, (m, e) in rc.items()]
                 ).to_csv(os.path.join(od, "real_T1_counts.tsv"), sep="\t", index=False)
    pd.DataFrame([dict(sample=a.sample, genes=g, **m) for g, m in t3_real.items()]).to_csv(os.path.join(od, "T3_real.tsv"), sep="\t", index=False)
    if not sets:
        print(pd.read_csv(os.path.join(od, "real_T1_counts.tsv"), sep="\t").to_string(index=False))
        print(pd.read_csv(os.path.join(od, "T3_real.tsv"), sep="\t").to_string(index=False)); return

    for st, globs in sets.items():
        T, files = load(globs); n = T["seeds"].size
        comp.append(dict(setting=st, n=n, files=len(files), seed_min=int(T["seeds"].min()), seed_max=int(T["seeds"].max()),
                         contiguous=bool((np.diff(T["seeds"]) == 1).all()), sec_median=float(np.nanmedian(T["sec"])),
                         sec_total=float(np.nansum(T["sec"])), interface_mean=float(np.nanmean(T["interface"])),
                         interface_sd=float(np.nanstd(T["interface"], ddof=1)) if np.isfinite(T["interface"]).sum() > 1 else np.nan,
                         n_with_interface=int(np.isfinite(T["interface"]).sum()),
                         edge_units_range=f"{T['n_edge_units'].min()}-{T['n_edge_units'].max()}",
                         core_units_range=f"{T['n_core_units'].min()}-{T['n_core_units'].max()}"))
        for rule in K.RULES:
            nm = S1.counts(T["lfc_obs"], T["q_obs"], rule); ne = S1.counts(T["lfc_enh"], T["q_enh"], rule)
            D = ne - nm; Drel = D / (ne + nm + 1); rm, re_ = rc[rule]; Dr = re_ - rm; Drr = Dr / (re_ + rm + 1)
            for met, v, rv in (("D", D, Dr), ("D_rel", Drel, Drr)):
                t1_rows.append(S1.qtab(rv, v, K.emp_p(v, rv), setting=st, rule=rule, metric=met, N_meas_real=rm, N_enh_real=re_,
                                       frac_null_any_DEG=float(((nm > 0) | (ne > 0)).mean()),
                                       frac_null_enh_gt_meas=float((D > 0).mean()), frac_null_enh_lt_meas=float((D < 0).mean())))
            t1_rep += [dict(setting=st, seed=int(s), rule=rule, N_meas=int(x), N_enh=int(y), D=int(d), D_rel=float(dr))
                       for s, x, y, d, dr in zip(T["seeds"], nm, ne, D, Drel)]
        pg = {}
        for dt, key in (("meas", "lfc_obs"), ("enh", "lfc_enh")):
            k = (np.abs(T[key]) >= np.abs(real[key])[None]).sum(0); pg[dt] = (k + 1) / (n + 1)
        qg = {dt: M.bh(pg[dt]) for dt in pg}
        row = dict(setting=st, n=n, p_min=1 / (n + 1))
        for qc in (0.05, 0.1):
            x, y = qg["meas"] < qc, qg["enh"] < qc
            row.update({f"N_meas_q{qc:g}": int(x.sum()), f"N_enh_q{qc:g}": int(y.sum()), f"overlap_q{qc:g}": int((x & y).sum()),
                        f"ratio_enh_meas_q{qc:g}": float(y.sum() / x.sum()) if x.sum() else np.nan})
        x, y = pg["meas"] <= 0.01, pg["enh"] <= 0.01
        row.update(N_meas_p01=int(x.sum()), N_enh_p01=int(y.sum()), overlap_p01=int((x & y).sum()),
                   ratio_enh_meas_p01=float(y.sum() / x.sum()) if x.sum() else np.nan,
                   N_meas_at_pmin=int((pg["meas"] == 1 / (n + 1)).sum()), N_enh_at_pmin=int((pg["enh"] == 1 / (n + 1)).sum()),
                   spearman_mlog10p=float(spearmanr(-np.log10(pg["meas"]), -np.log10(pg["enh"])).correlation))
        t2_rows.append(row)
        DEo = (real["q_obs"] < .05) & (np.abs(real["lfc_obs"]) >= .1); DEe = (real["q_enh"] < .05) & (np.abs(real["lfc_enh"]) >= .1)
        t2_gene.append(pd.DataFrame(dict(setting=st, gene=genes, lfc_meas=real["lfc_obs"], lfc_enh=real["lfc_enh"],
                                         p_meas=pg["meas"], p_enh=pg["enh"], q_meas=qg["meas"], q_enh=qg["enh"],
                                         DE_orig_meas=DEo, DE_orig_enh=DEe)))
        mets = {"all": [], "top100": []}
        for i in range(n):
            d = {k: T[k][i] for k in ["lfc_obs", "lfc_enh", "lfc_A", "lfc_B"]}
            top = np.argsort(-np.abs(d["lfc_obs"]), kind="stable")[:K.TOPN]
            for gs, idx in (("all", None), ("top100", top)):
                m = t3(d, idx); mets[gs].append(m)
                t3_rep.append(dict(setting=st, seed=int(T["seeds"][i]), genes=gs, **m))
        for gs in mets:
            for met, lab in (("slope_corr", "(c) slope / lambda"), ("slope", "(a) OLS slope"), ("pearson", "(b) Pearson r"),
                             ("lam", "lambda (reliability)"), ("r_half", "split-half r")):
                v = np.array([m[met] for m in mets[gs]], float); rv = t3_real[gs][met]
                t3_rows.append(S1.qtab(rv, v, K.emp_p(v, rv), setting=st, genes=gs, metric=met, label=lab,
                                       null_min=float(np.nanmin(v)), null_max=float(np.nanmax(v))))
        print(f"[{a.sample} {st}] n={n} {time.time()-t0:.0f}s", flush=True)

    pd.DataFrame(t1_rows).to_csv(os.path.join(od, "T1_main_table.tsv"), sep="\t", index=False)
    pd.DataFrame(t1_rep).to_csv(os.path.join(od, "T1_per_partition.tsv"), sep="\t", index=False)
    pd.DataFrame(t2_rows).to_csv(os.path.join(od, "T2_main_table.tsv"), sep="\t", index=False)
    pd.concat(t2_gene).to_csv(os.path.join(od, "T2_per_gene.tsv"), sep="\t", index=False)
    pd.DataFrame(t3_rows).to_csv(os.path.join(od, "T3_main_table.tsv"), sep="\t", index=False)
    pd.DataFrame(t3_rep).to_csv(os.path.join(od, "T3_per_partition.tsv"), sep="\t", index=False)
    pd.DataFrame(comp).to_csv(os.path.join(od, "completeness_timing.tsv"), sep="\t", index=False)
    K.jdump(dict(sample=a.sample, real=real_path, real_counts=rc, settings=sets), os.path.join(od, "inputs.json"))
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    for nm, f in (("completeness", "completeness_timing.tsv"), ("T1", "T1_main_table.tsv"), ("T2", "T2_main_table.tsv"),
                  ("T3", "T3_main_table.tsv")):
        print(f"==== {nm}"); print(pd.read_csv(os.path.join(od, f), sep="\t").to_string(index=False))


if __name__ == "__main__":
    main()
