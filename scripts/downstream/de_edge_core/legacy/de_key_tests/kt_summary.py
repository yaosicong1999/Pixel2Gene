#!/usr/bin/env python
"""T1-T3 summary over the stored random partitions (phase 1).

T1 and T2 read the stored de_null per-gene log2FC / q (float32, pergene_*.npz) and the stored real table
(real_phase2/P11_DE_target4000_rerun.tsv); the recomputed float64 values from tasks/ are used as a
cross-check (identical DEG counts / p_g expected). T3 needs the binomial halves and uses tasks/ only.

Empirical P = (k + 1) / (n + 1), one-sided, k = #null >= real.
  T1  D = N_enh - N_meas and D_rel = D / (N_enh + N_meas + 1), per decision rule (common_kt.RULES)
  T2  p_g = (#{|log2FC_null| >= |log2FC_real|} + 1) / (n + 1) per gene and data type; BH within data type
  T3  (a) OLS slope enh on meas, (b) Pearson r, (c) slope / lambda (Spearman-Brown split-half reliability)
      on all 1,000 genes; sensitivity on the 100 genes with the largest |log2FC_meas| of that partition
"""
import os, sys, glob, time
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_kt as K
M = K.M
OD = os.path.join(K.OUT, "phase1")


def log(*x):
    print(*x, flush=True)


def load_stored(setting):
    d = os.path.join(K.DE_NULL, K.SETTINGS[setting][0])
    fs = sorted(glob.glob(os.path.join(d, "pergene_*.npz")))
    seeds, st = [], []
    for f in fs:
        P = np.load(f); seeds.append(P["seeds"]); st.append(P["stats"])
        genes = list(P["genes"])
    seeds = np.concatenate(seeds); st = np.concatenate(st); o = np.argsort(seeds)
    return seeds[o], st[o], genes   # stats: n x 4 (lfc_obs, q_obs, lfc_enh, q_enh) x G


def load_tasks(setting):
    pat = "unit_shuffle_seeds*.npz" if setting == "unit_shuffle" else f"{setting}_seeds*.npz"
    fs = sorted(glob.glob(os.path.join(K.OUT, "tasks", pat)))
    keys = ["lfc_obs", "q_obs", "lfc_enh", "q_enh", "lfc_A", "lfc_B"]
    acc = {k: [] for k in keys + ["seeds", "sec", "n_edge_units", "n_core_units"]}
    for f in fs:
        P = np.load(f)
        for k in acc: acc[k].append(P[k])
    out = {k: np.concatenate(v) for k, v in acc.items()}
    o = np.argsort(out["seeds"])
    return {k: v[o] for k, v in out.items()}, len(fs)


def counts(lfc, q, rule):
    qc, lc = K.RULES[rule]
    return ((q < qc) & (np.abs(lfc) >= lc)).sum(-1)


def qtab(real, null, P_info, **kw):
    null = np.asarray(null, float); ok = np.isfinite(null)
    p, k, n = P_info
    return dict(**kw, real=real, null_median=float(np.median(null[ok])) if ok.any() else np.nan,
                null_q95=float(np.quantile(null[ok], 0.95)) if ok.any() else np.nan,
                null_mean=float(null[ok].mean()) if ok.any() else np.nan, k=k, n=n, n_nan=int((~ok).sum()), P=p)


def main():
    os.makedirs(OD, exist_ok=True); t0 = time.time()
    ref = pd.read_csv(os.path.join(K.DE_NULL, "real_phase2", "P11_DE_target4000_rerun.tsv"), sep="\t")
    genes = list(ref.gene); G = len(genes)
    real = dict(lfc_obs=ref.log2FC_obs.values, q_obs=ref.q_obs.values, lfc_enh=ref.log2FC_enh.values, q_enh=ref.q_enh.values)
    R = np.load(os.path.join(K.OUT, "tasks", "real.npz"))
    realr = {k: R[k][0] for k in ["lfc_obs", "q_obs", "lfc_enh", "q_enh", "lfc_A", "lfc_B"]}
    assert list(R["genes"]) == genes

    t1_rows, t1_rep, t2_rows, t2_gene, t3_rows, t3_rep, chk_rows, timing = [], [], [], [], [], [], [], []
    real_counts = {}
    for rule in K.RULES:
        nm, ne = int(counts(real["lfc_obs"], real["q_obs"], rule)), int(counts(real["lfc_enh"], real["q_enh"], rule))
        nmr, ner = int(counts(realr["lfc_obs"], realr["q_obs"], rule)), int(counts(realr["lfc_enh"], realr["q_enh"], rule))
        real_counts[rule] = (nm, ne)
        chk_rows.append(dict(setting="real", rule=rule, stored_meas=nm, stored_enh=ne, recomputed_meas=nmr, recomputed_enh=ner))
    shared_orig = int(((real["q_obs"] < .05) & (np.abs(real["lfc_obs"]) >= .1) &
                       (real["q_enh"] < .05) & (np.abs(real["lfc_enh"]) >= .1)).sum())

    # real T3
    def t3(dd, idx=None):
        x, y, a, b = dd["lfc_obs"], dd["lfc_enh"], dd["lfc_A"], dd["lfc_B"]
        if idx is not None: x, y, a, b = x[idx], y[idx], a[idx], b[idx]
        return K.retention(x, y, a, b)
    top_real = np.argsort(-np.abs(realr["lfc_obs"]), kind="stable")[:K.TOPN]
    t3_real = {"all": t3(realr), "top100": t3(realr, top_real)}

    for setting in K.SETTINGS:
        seeds, st, sg = load_stored(setting); assert sg == genes
        T, nf = load_tasks(setting); n = seeds.size
        assert (T["seeds"] == seeds).all(), f"{setting}: recomputed seeds differ from stored"
        timing.append(dict(setting=setting, n=n, files=nf, sec_median=float(np.nanmedian(T["sec"])),
                           sec_total=float(np.nansum(T["sec"]))))
        # ---------------- T1
        for rule in K.RULES:
            nm = counts(st[:, 0], st[:, 1], rule); ne = counts(st[:, 2], st[:, 3], rule)
            nmr = counts(T["lfc_obs"], T["q_obs"], rule); ner = counts(T["lfc_enh"], T["q_enh"], rule)
            chk_rows.append(dict(setting=setting, rule=rule, n=n, partitions_count_differs_meas=int((nm != nmr).sum()),
                                 partitions_count_differs_enh=int((ne != ner).sum()),
                                 max_abs_count_diff=int(max(np.abs(nm - nmr).max(), np.abs(ne - ner).max()))))
            D = ne - nm; Drel = D / (ne + nm + 1)
            rm, re_ = real_counts[rule]; Dr = re_ - rm; Drr = Dr / (re_ + rm + 1)
            t1_rows.append(qtab(Dr, D, K.emp_p(D, Dr), setting=setting, rule=rule, metric="D", N_meas_real=rm, N_enh_real=re_,
                                frac_null_enh_gt_meas=float((D > 0).mean()), frac_null_enh_lt_meas=float((D < 0).mean())))
            t1_rows.append(qtab(Drr, Drel, K.emp_p(Drel, Drr), setting=setting, rule=rule, metric="D_rel",
                                N_meas_real=rm, N_enh_real=re_,
                                frac_null_enh_gt_meas=float((D > 0).mean()), frac_null_enh_lt_meas=float((D < 0).mean())))
            for i, sd in enumerate(seeds):
                t1_rep.append(dict(setting=setting, seed=int(sd), rule=rule, N_meas=int(nm[i]), N_enh=int(ne[i]),
                                   D=int(D[i]), D_rel=float(Drel[i])))
        # ---------------- T2 (stored float32 nulls; real cast to float32 so both sides share the precision)
        pg = {}
        for dt, j in (("meas", 0), ("enh", 2)):
            rk = np.abs(real["lfc_" + ("obs" if dt == "meas" else "enh")].astype(np.float32))
            k = (np.abs(st[:, j]) >= rk[None]).sum(0); pg[dt] = (k + 1) / (n + 1)
            # recomputed float64 cross-check
            rkr = np.abs(realr["lfc_" + ("obs" if dt == "meas" else "enh")])
            kr = (np.abs(T["lfc_" + ("obs" if dt == "meas" else "enh")]) >= rkr[None]).sum(0)
            chk_rows.append(dict(setting=setting, rule=f"T2_k_{dt}", n=n, genes_k_differs=int((k != kr).sum()),
                                 max_abs_k_diff=int(np.abs(k - kr).max())))
        qg = {dt: M.bh(pg[dt]) for dt in pg}
        row = dict(setting=setting, n=n, p_min=1 / (n + 1))
        for qc in (0.05, 0.1):
            a, b = qg["meas"] < qc, qg["enh"] < qc
            row.update({f"N_meas_q{qc:g}": int(a.sum()), f"N_enh_q{qc:g}": int(b.sum()), f"overlap_q{qc:g}": int((a & b).sum()),
                        f"ratio_enh_meas_q{qc:g}": float(b.sum() / a.sum()) if a.sum() else np.nan})
        a, b = pg["meas"] <= 0.01, pg["enh"] <= 0.01
        row.update(N_meas_p01=int(a.sum()), N_enh_p01=int(b.sum()), overlap_p01=int((a & b).sum()),
                   ratio_enh_meas_p01=float(b.sum() / a.sum()) if a.sum() else np.nan,
                   N_meas_at_pmin=int((pg["meas"] == 1 / (n + 1)).sum()), N_enh_at_pmin=int((pg["enh"] == 1 / (n + 1)).sum()),
                   spearman_mlog10p=float(spearmanr(-np.log10(pg["meas"]), -np.log10(pg["enh"])).correlation))
        t2_rows.append(row)
        t2_gene.append(pd.DataFrame(dict(setting=setting, gene=genes, lfc_meas=real["lfc_obs"], lfc_enh=real["lfc_enh"],
                                         p_meas=pg["meas"], p_enh=pg["enh"], q_meas=qg["meas"], q_enh=qg["enh"],
                                         DE_orig_meas=ref.obs_DE.values, DE_orig_enh=ref.enh_DE.values)))
        # ---------------- T3 (recomputed)
        mets = {"all": [], "top100": []}
        for i in range(n):
            d = {k: T[k][i] for k in ["lfc_obs", "lfc_enh", "lfc_A", "lfc_B"]}
            top = np.argsort(-np.abs(d["lfc_obs"]), kind="stable")[:K.TOPN]
            for gs, idx in (("all", None), ("top100", top)):
                m = t3(d, idx); mets[gs].append(m)
                t3_rep.append(dict(setting=setting, seed=int(seeds[i]), genes=gs, **m,
                                   n_edge_units=int(T["n_edge_units"][i]), n_core_units=int(T["n_core_units"][i])))
        for gs in mets:
            for met, lab in (("slope_corr", "(c) slope / lambda"), ("slope", "(a) OLS slope"), ("pearson", "(b) Pearson r"),
                             ("lam", "lambda (reliability)"), ("r_half", "split-half r")):
                v = np.array([m[met] for m in mets[gs]], float); rv = t3_real[gs][met]
                t3_rows.append(qtab(rv, v, K.emp_p(v, rv), setting=setting, genes=gs, metric=met, label=lab))
        log(f"[{setting}] n={n} done {time.time()-t0:.0f}s")

    t1 = pd.DataFrame(t1_rows); t2 = pd.DataFrame(t2_rows); t3df = pd.DataFrame(t3_rows)
    t1.to_csv(os.path.join(OD, "T1_main_table.tsv"), sep="\t", index=False)
    pd.DataFrame(t1_rep).to_csv(os.path.join(OD, "T1_per_partition.tsv"), sep="\t", index=False)
    t2.to_csv(os.path.join(OD, "T2_main_table.tsv"), sep="\t", index=False)
    pd.concat(t2_gene).to_csv(os.path.join(OD, "T2_per_gene.tsv"), sep="\t", index=False)
    t3df.to_csv(os.path.join(OD, "T3_main_table.tsv"), sep="\t", index=False)
    pd.DataFrame(t3_rep).to_csv(os.path.join(OD, "T3_per_partition.tsv"), sep="\t", index=False)
    pd.DataFrame([dict(genes=gs, **m) for gs, m in t3_real.items()]).to_csv(os.path.join(OD, "T3_real.tsv"), sep="\t", index=False)
    pd.DataFrame(chk_rows).to_csv(os.path.join(OD, "check_stored_vs_recomputed.tsv"), sep="\t", index=False)
    pd.DataFrame(timing).to_csv(os.path.join(OD, "timing.tsv"), sep="\t", index=False)
    o = t1[(t1.setting == K.MAIN_NULL) & (t1.rule == K.ORIG_RULE) & (t1.metric == "D")].iloc[0]
    rep = dict(real_meas=real_counts[K.ORIG_RULE][0], real_enh=real_counts[K.ORIG_RULE][1], real_shared=shared_orig,
               P_T1_orig_ell27=o.P, k=o.k, n=o.n, expected=dict(meas=91, enh=158, shared=52, P=0.018))
    rep["ok"] = bool(rep["real_meas"] == 91 and rep["real_enh"] == 158 and shared_orig == 52 and round(o.P, 3) == 0.018)
    K.jdump(rep, os.path.join(OD, "step0_reproduction.json")); log("[step0]", rep)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    for nm, df in (("T1", t1), ("T2", t2), ("T3", t3df)):
        log(f"==== {nm}"); log(df.to_string(index=False))
    log(f"[done] {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
