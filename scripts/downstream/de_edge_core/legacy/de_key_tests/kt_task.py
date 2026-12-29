#!/usr/bin/env python
"""Per-partition recomputation for T1-T3 from the stored random partitions (read only).

For each partition (real, GRF labels from de_null/null_grf_ell*/labels_*.npz, unit-label permutations
from de_null/null_unit_shuffle/perms_*.npz):
  METIS units exactly as de_null (DNR.partition, target 4000, min_component 2000)
  -> unit sums of measured counts, enhanced values, and the binomial half A (B = measured - A)
  -> log2(CPM + 1) (pilot C.norm = original normalisation)
  -> log2FC and BH q of the original two-sided Mann-Whitney (M.de) for measured and enhanced
  -> log2FC of halves A and B (for the T3 reliability)
Saved per task as tasks/<setting>_seeds<a>-<b>.npz. The stored de_null per-gene log2FC / q (float32)
of the same seeds are compared and the differences written to the log and the npz.
"""
import os, sys, time, argparse, resource
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_kt as K
C, DNR, M = K.C, K.DNR, K.M


def log(*x):
    print(*x, flush=True)


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def stats_for(memb, n_pb, X):
    S = K.indicator(memb, n_pb)
    so = K.unit_sums(S, X["o"]); se = K.unit_sums(S, X["e"]); sa = K.unit_sums(S, X["a"])
    return dict(o=C.norm(so), e=C.norm(se), a=C.norm(sa), b=C.norm(so - sa))


def run_one(L, e, c):
    fco, qo = M.de(L["o"], e, c); fce, qe = M.de(L["e"], e, c)
    return dict(lfc_obs=fco, q_obs=qo, lfc_enh=fce, q_enh=qe,
                lfc_A=K.lfc(L["a"], e, c), lfc_B=K.lfc(L["b"], e, c),
                n_edge_units=int(e.sum()), n_core_units=int(c.sum()))


def compare_stored(recs, seeds, stored_path):
    """max |diff| of log2FC and q vs the stored float32 de_null per-gene table; DE flag mismatches per rule."""
    P = np.load(stored_path); pos = {int(s): i for i, s in enumerate(P["seeds"])}
    st = P["stats"]  # seeds x 4 (log2FC_obs, q_obs, log2FC_enh, q_enh) x genes
    out = dict(max_dlfc=0.0, max_dq=0.0, flag_mismatch={r: 0 for r in K.RULES}, count_mismatch={r: 0 for r in K.RULES})
    for sd, r in zip(seeds, recs):
        s = st[pos[int(sd)]].astype(np.float64)
        for j, (fk, qk) in enumerate((("lfc_obs", "q_obs"), ("lfc_enh", "q_enh"))):
            out["max_dlfc"] = max(out["max_dlfc"], float(np.abs(r[fk] - s[2 * j]).max()))
            out["max_dq"] = max(out["max_dq"], float(np.abs(r[qk] - s[2 * j + 1]).max()))
            for rn, (qc, lc) in K.RULES.items():
                a = (r[qk] < qc) & (np.abs(r[fk]) >= lc); b = (s[2 * j + 1] < qc) & (np.abs(s[2 * j]) >= lc)
                out["flag_mismatch"][rn] += int((a != b).sum()); out["count_mismatch"][rn] += int(a.sum() != b.sum())
    return out


def save(path, seeds, recs, extra):
    keys = ["lfc_obs", "q_obs", "lfc_enh", "q_enh", "lfc_A", "lfc_B"]
    np.savez_compressed(path, seeds=np.array(seeds), genes=np.array(extra.pop("genes")),
                        **{k: np.stack([r[k] for r in recs]) for k in keys},
                        n_edge_units=np.array([r["n_edge_units"] for r in recs]),
                        n_core_units=np.array([r["n_core_units"] for r in recs]),
                        sec=np.array([r.get("sec", np.nan) for r in recs]),
                        **{k: np.array(v) for k, v in extra.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True, choices=["real_shuffle"] + [s for s in K.SETTINGS if s.startswith("grf")])
    ap.add_argument("--file_index", type=int, default=0, help="grf: index into the sorted labels files")
    a = ap.parse_args()
    td = os.path.join(K.OUT, "tasks"); os.makedirs(td, exist_ok=True)
    t0 = time.time(); D = C.load_ro(); W = D["W"]; rows, cols = D["rows"], D["cols"]
    X = dict(o=np.asarray(D["Xo"]), e=np.asarray(D["Xe"]), a=np.load(K.HALF_A))
    log(f"[load] sp={rows.size} genes={len(D['genes'])} {time.time()-t0:.0f}s rss={rss():.1f}GB")

    if a.setting == "real_shuffle":
        memb, pbr, npb, excl = DNR.partition(D["regM"], rows, cols, W, K.TARGET, K.MIN_COMP)
        L = stats_for(memb, npb, X); e0, c0 = pbr == "edge", pbr == "core"
        r = run_one(L, e0, c0)
        ref = pd.read_csv(os.path.join(K.DE_NULL, "real_phase2", "P11_DE_target4000_rerun.tsv"), sep="\t")
        assert list(ref.gene) == D["genes"]
        deo = (r["q_obs"] < .05) & (np.abs(r["lfc_obs"]) >= .1); dee = (r["q_enh"] < .05) & (np.abs(r["lfc_enh"]) >= .1)
        chk = dict(n_units=[int(e0.sum()), int(c0.sum())], obs_DE=int(deo.sum()), enh_DE=int(dee.sum()),
                   shared=int((deo & dee).sum()),
                   max_dlfc_vs_rerun=float(max(np.abs(r["lfc_obs"] - ref.log2FC_obs).max(), np.abs(r["lfc_enh"] - ref.log2FC_enh).max())),
                   max_dq_vs_rerun=float(max(np.abs(r["q_obs"] - ref.q_obs).max(), np.abs(r["q_enh"] - ref.q_enh).max())),
                   flags_equal=bool((deo == ref.obs_DE.values).all() and (dee == ref.enh_DE.values).all()))
        pt = "/project/pixel2gene/data_revision2/de_pilot/phase2/tasks/p0.5_s0.npz"
        P = np.load(pt)
        chk["pilot_p0.5_s0"] = dict(file=pt,
                                    max_dlfc_A=float(np.abs(P["t4000_m2000__obs_lfc"] - r["lfc_A"]).max()),
                                    max_dlfc_B=float(np.abs(P["t4000_m2000__comp_lfc"] - r["lfc_B"]).max()),
                                    r_half=float(np.corrcoef(r["lfc_A"], r["lfc_B"])[0, 1]))
        log("[real]", chk)
        K.jdump(chk, os.path.join(td, "real_check.json"))
        save(os.path.join(td, "real.npz"), [-1], [r], dict(genes=D["genes"], unit_region=pbr))

        Pm = np.load(os.path.join(K.DE_NULL, "null_unit_shuffle", "perms_unit_shuffle_seeds0-500.npz"), allow_pickle=True)
        assert (Pm["real_unit_region"] == pbr).all(), "real unit order differs from the stored permutation file"
        seeds = [int(s) for s in Pm["seeds"]]; recs = []
        for i, sd in enumerate(seeds):
            t1 = time.time(); e = Pm["unit_is_edge"][i].astype(bool); c = ~e
            rr = run_one(L, e, c); rr["sec"] = time.time() - t1; recs.append(rr)
            if i % 50 == 0:
                log(f"  shuffle seed={sd} {rr['sec']:.1f}s")
        cmp = compare_stored(recs, seeds, os.path.join(K.DE_NULL, "null_unit_shuffle", "pergene_unit_shuffle_seeds0-500.npz"))
        log("[unit_shuffle] vs stored:", cmp)
        save(os.path.join(td, "unit_shuffle_seeds0-500.npz"), seeds, recs,
             dict(genes=D["genes"], max_dlfc_vs_stored=cmp["max_dlfc"], max_dq_vs_stored=cmp["max_dq"],
                  flag_mismatch_rules=list(cmp["flag_mismatch"]), flag_mismatch=list(cmp["flag_mismatch"].values()),
                  count_mismatch=list(cmp["count_mismatch"].values())))
    else:
        f = K.grf_label_files(a.setting)[a.file_index]
        Lb = np.load(f); seeds = [int(s) for s in Lb["seeds"]]
        assert int(Lb["n_sp"]) == rows.size
        tag = os.path.basename(f).replace("labels_", "").replace(".npz", "")
        log(f"[{a.setting}] {f} seeds {seeds[0]}..{seeds[-1]}")
        recs = []; mets = []
        for i, sd in enumerate(seeds):
            t1 = time.time(); lab = K.unpack_labels(Lb, i)
            memb, pbr, npb, excl = DNR.partition(lab, rows, cols, W, K.TARGET, K.MIN_COMP)
            tm = time.time() - t1
            L = stats_for(memb, npb, X)
            rr = run_one(L, pbr == "edge", pbr == "core"); rr["sec"] = time.time() - t1; recs.append(rr); mets.append(tm)
            log(f"  seed={sd} units {rr['n_edge_units']}/{rr['n_core_units']} {rr['sec']:.1f}s (metis {tm:.1f}s) rss={rss():.1f}GB")
        sp = os.path.join(os.path.dirname(f), os.path.basename(f).replace("labels_", "pergene_"))
        cmp = compare_stored(recs, seeds, sp)
        log(f"[{a.setting}] vs stored:", cmp)
        save(os.path.join(td, f"{tag}.npz"), seeds, recs,
             dict(genes=D["genes"], sec_metis=mets, max_dlfc_vs_stored=cmp["max_dlfc"], max_dq_vs_stored=cmp["max_dq"],
                  flag_mismatch_rules=list(cmp["flag_mismatch"]), flag_mismatch=list(cmp["flag_mismatch"].values()),
                  count_mismatch=list(cmp["count_mismatch"].values())))
    log(f"[done] {time.time()-t0:.0f}s rss={rss():.1f}GB")


if __name__ == "__main__":
    main()
