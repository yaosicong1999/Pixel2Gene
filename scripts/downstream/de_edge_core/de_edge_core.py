#!/usr/bin/env python
"""LUAD P11 edge-core DE (R1 #2): rerun of the de_key_tests analyses on the RETRAINED prediction.

Everything except the enhanced matrix is held fixed and read from the old (read-only) results:
  superpixel set / order      edge_mask_raw.png + core_mask.png (P11_Tumor_detection) x measured barcodes
  genes                       the 1,000 genes of the old cache (ACTIVE/de_null/cache/meta.json), same order
  measured counts             old cache Xo.npy; binomial half A: de_key_tests/cache/Xo_half_A_p0.5_s0.npy
  partitions                  stored GRF label files (ell 27 / 32 / 64, seeds 0..1999) and the stored
                              500 unit-label permutations; nothing is regenerated
  pipeline                    legacy/ (verbatim copies of de_null, de_pilot, de_key_tests code):
                              METIS units (target 4000, min_component 2000) -> unit sums -> CPM over the
                              1,000 genes -> log2(CPM + 1) -> log2FC edge - core, Mann-Whitney + BH
Only Xe changes: the retrained prediction (cnts-super/<gene>.pickle), sampled at the same superpixels.

Steps (see run_de_edge_core.sh):
  check     paths, grid shapes, gene coverage, partition files (light; no expression loaded)
  prep      new enhanced cache OUT/cache/Xe.npy (+ per-gene agreement with the old enhanced values)
  tasks     write OUT/tasks.txt (one line per job-array task)
  task      one task: REAL (real partition + unit shuffle) or one stored GRF label file
  summary   letter numbers for OLD and NEW tasks with the same code -> results/old_vs_new.tsv etc.

DE_SAMPLE=P24 (Supplementary Fig. 6): the same analysis for LUAD P24, whose old run is de_key_tests/phase2/P24
(enhanced = the P24 model's own prediction, exp1_P24_predict_hipt_raw; new = xenium/LUAD_P24_full/in_sample,
the same P24 -> P24 design). Old partitions: 500 GRF labels at ell 26 (calibration/ell_star.json) and 500 unit
permutations. The GRF null is topped up to 2,000 (as P11) by generating seeds 500..1999 with the UNCHANGED
generator (de_null_run.grf_labels, default_rng(seed), as kt_task2.py --mode grf); `check` regenerates stored seeds
and requires them to be bit-identical. New labels go to OUT/null_grf_ell26/; the old folders are not written.
The summary reports old (500), new_oldseeds (new prediction, the same 500 stored partitions) and new (2,000).
"""
import os, sys, glob, json, time, argparse, pickle, resource
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "legacy", "de_key_tests"))
import common_kt as K          # legacy, unchanged (imports legacy de_pilot/common.py and de_null/de_null_run.py)
import kt_task as T1           # legacy: stats_for, run_one, save
import kt_summary as S1        # legacy: counts, qtab
C, DNR, M = K.C, K.DNR, K.M

R2 = os.environ.get("DE_R2", "/project/pixel2gene/data_revision2")   # override only for tests
FD = os.environ.get("DE_FD", "/project/pixel2gene/fuduan_data")         # override only for tests
OLD_DENULL = f"{R2}/ACTIVE/de_null"
OLD_KT = f"{R2}/de_key_tests"
SAMPLE = os.environ.get("DE_SAMPLE", "P11")
assert SAMPLE in ("P11", "P24"), SAMPLE
CFG = dict(
    out=os.environ.get("DE_OUT", f"{R2}/downstream/de_edge_core"),
    pred=os.environ.get("DE_PRED", f"{R2}/xenium/LUAD_P11_full/cross_sample/from_LUAD_P11/qc_predict_hipt/qc"),
    pref=os.environ.get("DE_PREF", "/project/pixel2gene/fuduan_data/P11_full/"),
    mask=os.environ.get("DE_MASK", "/project/pixel2gene/fuduan_data/P11_Tumor_detection"),
    old_pred="/project/pixel2gene/fuduan_data/P11_full/P11_predict_hipt_raw/filter_he_qc",
    old_cache=f"{OLD_DENULL}/cache",
    half_a=f"{OLD_KT}/cache/Xo_half_A_p0.5_s0.npy",
    perms=f"{OLD_DENULL}/null_unit_shuffle/perms_unit_shuffle_seeds0-500.npz",
    old_task_dirs=[f"{OLD_KT}/tasks", f"{OLD_KT}/phase2/P11/tasks"],
)
LABEL_GLOBS = {  # stored partitions (seed ranges as in de_key_tests phase 1 + 2)
    27: [f"{OLD_DENULL}/null_grf_ell27/labels_grf_ell27_seeds*.npz", f"{OLD_KT}/phase2/P11/null_grf_ell27/labels_grf_ell27_seeds*.npz"],
    32: [f"{OLD_DENULL}/null_grf_ell32/labels_grf_ell32_seeds*.npz", f"{OLD_KT}/phase2/P11/null_grf_ell32/labels_grf_ell32_seeds*.npz"],
    64: [f"{OLD_DENULL}/null_grf_ell64/labels_grf_ell64_seeds*.npz", f"{OLD_KT}/phase2/P11/null_grf_ell64/labels_grf_ell64_seeds*.npz"],
}
N_EXPECT = {27: 2000, 32: 2000, 64: 2000}
ELLS, MAIN_ELL, GEN = (27, 32, 64), 27, {}    # GEN: ell -> (first seed, stop, chunk) generated here (P24 only)
if SAMPLE == "P24":
    P24_OLD = f"{OLD_KT}/phase2/P24"
    CFG = dict(
        out=os.environ.get("DE_OUT", f"{R2}/downstream/de_edge_core_P24"),
        pred=os.environ.get("DE_PRED", f"{R2}/xenium/LUAD_P24_full/in_sample/qc_predict_hipt/qc"),
        pref=os.environ.get("DE_PREF", f"{FD}/P24/"),
        mask=os.environ.get("DE_MASK", f"{FD}/P24_Tumor_detection"),
        old_pred=f"{FD}/P24/exp1_P24_predict_hipt_raw/exp1",
        old_cache=f"{OLD_KT}/cache_P24",
        half_a=f"{OLD_KT}/cache_P24/Xo_half_A_p0.5_s0.npy",
        perms=f"{P24_OLD}/tasks/perms_unit_shuffle_seeds0-500.npz",
        old_task_dirs=[f"{P24_OLD}/tasks"],
    )
    ELLS, MAIN_ELL = (26,), 26
    LABEL_GLOBS = {26: [f"{P24_OLD}/null_grf_ell26/labels_grf_ell26_seeds*.npz",
                        f"{CFG['out']}/null_grf_ell26/labels_grf_ell26_seeds*.npz"]}
    _g0, _g1, _gc = (int(v) for v in os.environ.get("DE_P24_GEN", "500,2000,20").split(","))   # override only for tests
    N_EXPECT = {26: _g1}
    GEN = {26: (_g0, _g1, _gc)}
GENES_SHOW = ["GREM1", "SFRP2", "CXCL2", "NR4A1", "SULF1", "MMP14", "COL4A1"]


def log(*x):
    print(*x, flush=True)


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def jdump(o, p):
    K.jdump(o, p)


def label_files(ell):
    fs = []
    for g in LABEL_GLOBS[ell]:
        fs += glob.glob(g)
    seed0 = lambda f: int(os.path.basename(f).split("seeds")[1].split("-")[0])
    return sorted(fs, key=seed0)


def gen_labels(D, ell, seed):
    """kt_task2.gen, unchanged: pseudo-edge = the real number of edge superpixels, all measured tumour superpixels."""
    rows, cols = D["rows"], D["cols"]; n_edge = int((D["regM"] == "edge").sum())
    lab, _ = DNR.grf_labels(D, n_edge, float(ell), np.random.default_rng(seed), rows, cols, np.arange(rows.size))
    return lab


# ------------------------------------------------------------------ loading
def old_genes():
    m = json.load(open(os.path.join(CFG["old_cache"], "meta.json")))
    return m["genes"], int(m["n"])


def frame():
    """Superpixel set and order exactly as legacy C.load_ro (masks x measured barcodes); genes = old cache genes."""
    from PIL import Image
    import pyarrow.parquet as pq
    Image.MAX_IMAGE_PIXELS = None
    edge = np.asarray(Image.open(os.path.join(CFG["mask"], "edge_mask_raw.png"))) > 0
    core = np.asarray(Image.open(os.path.join(CFG["mask"], "core_mask.png"))) > 0
    H, W = edge.shape
    region = np.full(H * W, "", dtype=object); region[edge.ravel()] = "edge"; region[core.ravel()] = "core"
    idx = np.where(region != "")[0]
    cnts_path = CFG["pref"] + "cnts.parquet"
    genes, n_old = old_genes()
    bc = pd.read_parquet(cnts_path, columns=[genes[0]]).index.astype(str)
    parts = np.array([b.split("_") for b in bc], dtype=np.int64)
    pos = np.full(H * W, -1, np.int64); pos[parts[:, 1] * W + parts[:, 0]] = np.arange(len(bc))
    idxM = idx[pos[idx] >= 0]; regM = region[idxM]
    assert idxM.size == n_old, f"superpixel count {idxM.size} != old cache {n_old}"
    rows, cols = np.divmod(idxM, W)
    return dict(H=H, W=W, genes=genes, idxM=idxM, regM=regM, rows=rows, cols=cols)


def load_all(with_old_xe=False):
    D = frame()
    mo = json.load(open(os.path.join(CFG["out"], "cache", "meta.json")))
    assert mo["genes"] == D["genes"] and mo["n"] == D["idxM"].size, "new cache does not match"
    X = dict(o=np.asarray(np.load(os.path.join(CFG["old_cache"], "Xo.npy"), mmap_mode="r")),
             e=np.asarray(np.load(os.path.join(CFG["out"], "cache", "Xe.npy"), mmap_mode="r")),
             a=np.load(CFG["half_a"]))
    if with_old_xe:
        X["e_old"] = np.asarray(np.load(os.path.join(CFG["old_cache"], "Xe.npy"), mmap_mode="r"))
    return D, X


# ------------------------------------------------------------------ steps
def step_check():
    ok = True
    def chk(cond, msg):
        nonlocal ok
        log(("  OK   " if cond else "  FAIL ") + msg); ok &= bool(cond)
    from PIL import Image
    import pyarrow.parquet as pq
    Image.MAX_IMAGE_PIXELS = None
    log("[config]"); [log(f"  {k} = {v}") for k, v in CFG.items()]
    log(f"[prediction candidates for LUAD {SAMPLE} under the retrained pipeline]")
    for p in sorted(glob.glob(f"{R2}/xenium/LUAD_{SAMPLE}*/**/qc_predict_hipt/qc", recursive=True)):
        n = len(glob.glob(os.path.join(p, "cnts-super", "*.pickle")))
        oof = os.path.isfile(os.path.join(p, "oof", "oof_predictions.npy"))
        log(f"  {p}  genes={n} oof={oof}" + ("   <- DE_PRED" if os.path.normpath(p) == os.path.normpath(CFG['pred']) else ""))
    for k in ("pred", "pref", "mask", "old_cache", "half_a", "perms"):
        chk(os.path.exists(CFG[k]), f"exists {k}: {CFG[k]}")
    edge = np.asarray(Image.open(os.path.join(CFG["mask"], "edge_mask_raw.png"))) > 0
    log(f"[mask] grid {edge.shape}, edge px {int(edge.sum())}")
    genes, n_old = old_genes(); log(f"[old cache] {len(genes)} genes, {n_old} superpixels")
    have = [g for g in genes if os.path.isfile(os.path.join(CFG["pred"], "cnts-super", f"{g}.pickle"))]
    chk(len(have) == len(genes), f"new prediction has {len(have)}/{len(genes)} of the old genes"
        + ("" if len(have) == len(genes) else f"; missing e.g. {[g for g in genes if g not in set(have)][:10]}"))
    for lab, p in (("new", CFG["pred"]), ("old", CFG["old_pred"])):
        f = os.path.join(p, "cnts-super", f"{genes[0]}.pickle")
        if os.path.isfile(f):
            a = np.asarray(pickle.load(open(f, "rb")))
            log(f"[{lab} prediction] {genes[0]}: shape {a.shape} dtype {a.dtype} NaN {int(np.isnan(a).sum())} mean {np.nanmean(a):.4g}")
            if lab == "new": chk(a.shape == edge.shape, f"new prediction grid {a.shape} == mask grid {edge.shape}")
    avail = set(pq.ParquetFile(CFG["pref"] + "cnts.parquet").schema_arrow.names)
    chk(all(g in avail for g in genes), f"measured cnts.parquet has all {len(genes):,} genes")
    for ell in ELLS:
        fs = label_files(ell); n = sum(int(np.load(f)["seeds"].size) for f in fs)
        if ell in GEN:
            g0, g1, _ = GEN[ell]; have_gen = sum(int(np.load(f)["seeds"].size) for f in fs if os.path.dirname(f).startswith(CFG["out"]))
            chk(n - have_gen == g0, f"GRF ell {ell}: {n - have_gen} stored partitions (expected {g0}); "
                f"{have_gen} of {g1 - g0} to generate already done -> {N_EXPECT[ell]} in total")
        else:
            chk(n == N_EXPECT[ell], f"GRF ell {ell}: {len(fs)} label files, {n} partitions (expected {N_EXPECT[ell]})")
    for ell in GEN:   # the generator must reproduce the stored labels bit for bit
        f0 = [f for f in label_files(ell) if not os.path.dirname(f).startswith(CFG["out"])][0]
        Lb = np.load(f0); D = frame(); ok_n = 0; sds = [int(x) for x in Lb["seeds"][:3]]
        assert int(Lb["n_sp"]) == D["rows"].size, "stored labels: superpixel count differs"
        for i, sd in enumerate(sds):
            lab = gen_labels(D, ell, sd)
            ok_n += bool((np.packbits(lab == "edge") == Lb["is_edge_packed"][i]).all()
                         and (np.packbits(lab == "core") == Lb["is_core_packed"][i]).all())
        chk(ok_n == len(sds), f"GRF ell {ell}: regenerated seeds {sds} identical to {os.path.basename(f0)}: {ok_n}/{len(sds)}")
    for d in CFG["old_task_dirs"]:
        chk(os.path.isdir(d), f"old task dir {d} ({len(glob.glob(os.path.join(d, '*.npz')))} npz)")
    chk(not os.path.exists(os.path.join(CFG["out"], "tasks")) or True, f"output {CFG['out']} (exists={os.path.exists(CFG['out'])})")
    log("[check] " + ("ALL OK" if ok else "SOME CHECKS FAILED: do not submit"))
    sys.exit(0 if ok else 1)


def step_prep():
    od = os.path.join(CFG["out"], "cache"); os.makedirs(od, exist_ok=True)
    fe, fm = os.path.join(od, "Xe.npy"), os.path.join(od, "meta.json")
    if os.path.isfile(fm): sys.exit(f"{fm} exists; not overwriting")
    t0 = time.time(); D = frame(); idxM, genes = D["idxM"], D["genes"]; G = len(genes)
    Xe = np.lib.format.open_memmap(fe + ".tmp", mode="w+", dtype=np.float32, shape=(idxM.size, G))
    Xold = np.load(os.path.join(CFG["old_cache"], "Xe.npy"), mmap_mode="r")
    rows = []
    for j, g in enumerate(genes):
        a = np.asarray(pickle.load(open(os.path.join(CFG["pred"], "cnts-super", f"{g}.pickle"), "rb")), np.float32)
        assert a.shape == (D["H"], D["W"]), (g, a.shape)
        v = a.ravel()[idxM]; nan = int(np.isnan(v).sum())
        assert nan == 0, f"{g}: {nan} NaN at analysed superpixels"
        Xe[:, j] = v; o = np.asarray(Xold[:, j], np.float64)
        rows.append(dict(gene=g, mean_new=float(v.mean()), mean_old=float(o.mean()),
                         pearson_old_new=float(np.corrcoef(o, v)[0, 1]) if v.std() > 0 and o.std() > 0 else np.nan))
        if (j + 1) % 100 == 0: log(f"  {j + 1}/{G} genes {time.time() - t0:.0f}s")
    Xe.flush(); del Xe; os.replace(fe + ".tmp", fe)
    pd.DataFrame(rows).to_csv(os.path.join(od, "old_vs_new_enhanced_per_gene.tsv"), sep="\t", index=False)
    r = pd.DataFrame(rows)
    jdump(dict(genes=genes, n=int(idxM.size), pred=CFG["pred"], pref=CFG["pref"], mask=CFG["mask"],
               median_pearson_old_new=float(r.pearson_old_new.median()), sec=time.time() - t0), fm)
    log(f"[prep] done {time.time() - t0:.0f}s; median per-gene Pearson(old Xe, new Xe) = {r.pearson_old_new.median():.3f}")


def step_tasks():
    lines = ["REAL"]
    for ell in ELLS:
        lines += [f for f in label_files(ell) if not os.path.dirname(f).startswith(CFG["out"])]
        if ell in GEN:
            g0, g1, ch = GEN[ell]
            lines += [f"GEN:{ell}:{a}:{min(a + ch, g1)}" for a in range(g0, g1, ch)]
    p = os.path.join(CFG["out"], "tasks.txt"); os.makedirs(CFG["out"], exist_ok=True)
    open(p, "w").write("\n".join(lines) + "\n"); log(f"[tasks] {len(lines)} tasks -> {p}"); print(len(lines))


def old_task(name):
    for d in CFG["old_task_dirs"]:
        f = os.path.join(d, name)
        if os.path.isfile(f): return f
    return None


def compare_measured(recs, seeds, name):
    """New measured / half results must equal the old task file of the same name (same code, same inputs)."""
    f = old_task(name)
    if f is None: return dict(old_file=None)
    P = np.load(f); assert list(P["seeds"]) == list(seeds), "seed mismatch vs old task"
    d = {k: float(np.abs(np.stack([r[k] for r in recs]) - P[k]).max()) for k in ("lfc_obs", "q_obs", "lfc_A", "lfc_B")}
    d["old_vs_new_enh_lfc_maxdiff"] = float(np.abs(np.stack([r["lfc_enh"] for r in recs]) - P["lfc_enh"]).max())
    return dict(old_file=f, **{f"maxdiff_{k}": v for k, v in d.items()})


def sd_ratios(L, e, c):
    out = {}
    for nm, key in (("new", "e"), ("old", "e_old")):
        if key not in L: continue
        so = np.r_[L["o"][e].std(0), L["o"][c].std(0)]; se = np.r_[L[key][e].std(0), L[key][c].std(0)]
        out[nm] = dict(headline_ratio=float(np.median(se) / np.median(so)),
                       median_ratio_gene_compartment=float(np.median(se / so)),
                       median_ratio_edge=float(np.median(L[key][e].std(0) / L["o"][e].std(0))),
                       median_ratio_core=float(np.median(L[key][c].std(0) / L["o"][c].std(0))))
    return out


def step_task(spec):
    td = os.path.join(CFG["out"], "tasks"); os.makedirs(td, exist_ok=True)
    t0 = time.time(); D, X = load_all(with_old_xe=(spec == "REAL")); W, rows, cols = D["W"], D["rows"], D["cols"]
    log(f"[load] sp={rows.size} genes={len(D['genes'])} {time.time() - t0:.0f}s rss={rss():.1f}GB")
    if spec == "REAL":
        memb, pbr, npb, excl = DNR.partition(D["regM"], rows, cols, W, K.TARGET, K.MIN_COMP)
        L = T1.stats_for(memb, npb, X); e0, c0 = pbr == "edge", pbr == "core"
        S = K.indicator(memb, npb); L["e_old"] = C.norm(K.unit_sums(S, X["e_old"]))
        r = T1.run_one(L, e0, c0)
        cmpm = compare_measured([r], [-1], "real.npz")
        info = dict(n_units=[int(e0.sum()), int(c0.sum())], excluded_sp=excl, sd=sd_ratios(L, e0, c0),
                    r_half=float(np.corrcoef(r["lfc_A"], r["lfc_B"])[0, 1]), measured_vs_old=cmpm)
        log("[real]", info); jdump(info, os.path.join(td, "real_check.json"))
        T1.save(os.path.join(td, "real.npz"), [-1], [r], dict(genes=D["genes"], unit_region=pbr))
        Pm = np.load(CFG["perms"], allow_pickle=True)
        assert (Pm["real_unit_region"] == pbr).all(), "real unit order differs from the stored permutation file"
        seeds = [int(s) for s in Pm["seeds"]]; recs = []
        for i, sd in enumerate(seeds):
            t1 = time.time(); e = Pm["unit_is_edge"][i].astype(bool)
            rr = T1.run_one(L, e, ~e); rr["sec"] = time.time() - t1; recs.append(rr)
        name = "unit_shuffle_seeds0-500.npz"; cmpm = compare_measured(recs, seeds, name); log("[unit_shuffle] measured vs old:", cmpm)
        T1.save(os.path.join(td, name), seeds, recs, dict(genes=D["genes"], **{k: v for k, v in cmpm.items() if v is not None}))
    elif spec.startswith("GEN:"):
        _, ell, s0, s1 = spec.split(":"); ell, s0, s1 = int(ell), int(s0), int(s1)
        tag = f"grf_ell{ell}_seeds{s0}-{s1}"; out = os.path.join(td, f"{tag}.npz")
        if os.path.isfile(out): log(f"{out} exists; skipping"); return
        ld = os.path.join(CFG["out"], f"null_grf_ell{ell}"); os.makedirs(ld, exist_ok=True)
        recs, packed, geo = [], [], []
        for sd in range(s0, s1):
            t1 = time.time(); lab = gen_labels(D, ell, sd)
            memb, pbr, npb, excl = DNR.partition(lab, rows, cols, W, K.TARGET, K.MIN_COMP)
            L = T1.stats_for(memb, npb, X)
            rr = T1.run_one(L, pbr == "edge", pbr == "core"); rr["sec"] = time.time() - t1; recs.append(rr)
            packed.append((np.packbits(lab == "edge"), np.packbits(lab == "core"))); geo.append(DNR.interface(lab, rows, cols, W))
            log(f"  gen seed={sd} units {rr['n_edge_units']}/{rr['n_core_units']} interface {geo[-1]} {rr['sec']:.1f}s rss={rss():.1f}GB")
        lf = os.path.join(ld, f"labels_{tag}.npz")
        np.savez_compressed(lf + ".tmp.npz", seeds=np.arange(s0, s1), n_sp=rows.size,
                            is_edge_packed=np.stack([p[0] for p in packed]), is_core_packed=np.stack([p[1] for p in packed]))
        os.replace(lf + ".tmp.npz", lf)
        T1.save(out + ".tmp.npz", list(range(s0, s1)), recs, dict(genes=D["genes"], interface=geo, label_file=lf, ell=ell))
        os.replace(out + ".tmp.npz", out)
    else:
        f = spec; Lb = np.load(f); seeds = [int(s) for s in Lb["seeds"]]; assert int(Lb["n_sp"]) == rows.size
        name = os.path.basename(f).replace("labels_", ""); out = os.path.join(td, name)
        if os.path.isfile(out): log(f"{out} exists; skipping"); return
        recs = []; geo = []
        for i, sd in enumerate(seeds):
            t1 = time.time(); lab = K.unpack_labels(Lb, i)
            memb, pbr, npb, excl = DNR.partition(lab, rows, cols, W, K.TARGET, K.MIN_COMP)
            L = T1.stats_for(memb, npb, X)
            rr = T1.run_one(L, pbr == "edge", pbr == "core"); rr["sec"] = time.time() - t1; recs.append(rr)
            geo.append(DNR.interface(lab, rows, cols, W))
            log(f"  seed={sd} units {rr['n_edge_units']}/{rr['n_core_units']} {rr['sec']:.1f}s rss={rss():.1f}GB")
        cmpm = compare_measured(recs, seeds, name); log("[measured vs old]", cmpm)
        T1.save(out + ".tmp.npz", seeds, recs, dict(genes=D["genes"], interface=geo, label_file=f,
                                                     **{k: v for k, v in cmpm.items() if v is not None}))
        os.replace(out + ".tmp.npz", out)
    log(f"[done] {time.time() - t0:.0f}s rss={rss():.1f}GB")


# ------------------------------------------------------------------ summary
def load_tasks(dirs, pat, max_seed=None):
    fs = []
    for d in dirs:
        fs += glob.glob(os.path.join(d, pat))
    keys = ["lfc_obs", "q_obs", "lfc_enh", "q_enh", "lfc_A", "lfc_B", "seeds"]
    acc = {k: [] for k in keys}
    for f in fs:
        P = np.load(f)
        for k in keys: acc[k].append(P[k])
    T = {k: np.concatenate(v) for k, v in acc.items()}; o = np.argsort(T["seeds"]); T = {k: v[o] for k, v in T.items()}
    if max_seed is not None:
        keep = T["seeds"] < max_seed; T = {k: v[keep] for k, v in T.items()}
    assert np.unique(T["seeds"]).size == T["seeds"].size, "duplicate seeds"
    return T


def t2(T, real):
    n = T["seeds"].size; pg = {}
    for dt, key in (("meas", "lfc_obs"), ("enh", "lfc_enh")):
        k = (np.abs(T[key]) >= np.abs(real[key])[None]).sum(0); pg[dt] = (k + 1) / (n + 1)
    return pg, {dt: M.bh(p) for dt, p in pg.items()}


def loo_counts(A, q=0.05):
    N, G = A.shape; P = np.empty_like(A)
    for g in range(G):
        s = np.sort(A[:, g]); P[:, g] = (N - np.searchsorted(s, A[:, g], side="left")) / N
    return np.array([(M.bh(P[j]) < q).sum() for j in range(N)])


def summarize(label, dirs, real_path, od, max_seed=None):
    R = np.load(real_path); genes = list(R["genes"])
    real = {k: R[k][0] for k in ["lfc_obs", "q_obs", "lfc_enh", "q_enh", "lfc_A", "lfc_B"]}
    MAIN = f"grf_ell{MAIN_ELL}"
    out = {}; sets = {**{f"grf_ell{e}": f"grf_ell{e}_seeds*.npz" for e in ELLS}, "unit_shuffle": "unit_shuffle_seeds*.npz"}
    cnt = lambda lfc, q, rule: S1.counts(lfc, q, rule)
    for rule, nm in (("q05", "noLFC"), ("q05_lfc0.1", "lfc0.1"), ("q05_lfc0.25", "lfc0.25")):
        out[f"real_DEG_{nm}_meas"] = int(cnt(real["lfc_obs"], real["q_obs"], rule))
        out[f"real_DEG_{nm}_enh"] = int(cnt(real["lfc_enh"], real["q_enh"], rule))
    x, y = real["lfc_obs"], real["lfc_enh"]
    out["T3_real_slope"] = float(K.retention(x, y, real["lfc_A"], real["lfc_B"])["slope"])
    out["T3_real_slope_reverse"] = float(np.cov(x, y)[0, 1] / y.var(ddof=1))
    out["T3_real_slope_corr"] = float(K.retention(x, y, real["lfc_A"], real["lfc_B"])["slope_corr"])
    out["split_half_r"] = float(np.corrcoef(real["lfc_A"], real["lfc_B"])[0, 1])
    out["pearson_lfc_meas_enh"] = float(np.corrcoef(x, y)[0, 1])
    pergene = None
    for st, pat in sets.items():
        T = load_tasks(dirs, pat, max_seed if st != "unit_shuffle" else None); n = T["seeds"].size; out[f"{st}_n"] = n
        nm = cnt(T["lfc_obs"], T["q_obs"], "q05_lfc0.1"); ne = cnt(T["lfc_enh"], T["q_enh"], "q05_lfc0.1"); D = ne - nm
        rm, re_ = out["real_DEG_lfc0.1_meas"], out["real_DEG_lfc0.1_enh"]
        out[f"{st}_MW_frac_any_DEG_meas"] = float((nm > 0).mean()); out[f"{st}_MW_frac_any_DEG_enh"] = float((ne > 0).mean())
        out[f"{st}_MW_frac_enh_gt_meas"] = float((D > 0).mean()); out[f"{st}_MW_frac_enh_lt_meas"] = float((D < 0).mean())
        out[f"{st}_MW_median_D"] = float(np.median(D)); out[f"{st}_T1_gain_P"] = K.emp_p(D, re_ - rm)[0]
        if st == MAIN:
            f5 = T["seeds"] < 500
            out[f"{MAIN}_first500_MW_frac_enh_gt_meas"] = float((D[f5] > 0).mean())
            out[f"{MAIN}_first500_MW_frac_enh_lt_meas"] = float((D[f5] < 0).mean())
            out[f"{MAIN}_first500_T1_gain_P"] = K.emp_p(D[f5], re_ - rm)[0]
        pg, qg = t2(T, real); sm, se = qg["meas"] < .05, qg["enh"] < .05
        out[f"{st}_T2_meas"] = int(sm.sum()); out[f"{st}_T2_enh"] = int(se.sum())
        if st == MAIN:
            same = np.sign(x) == np.sign(y); eo = se & ~sm
            out.update(T2_both=int((sm & se).sum()), T2_enh_only=int(eo.sum()), T2_meas_only=int((sm & ~se).sum()),
                       T2_neither=int((~sm & ~se).sum()), T2_enh_only_same_sign=int((eo & same).sum()),
                       T2_enh_only_meas_lt0p1=int((eo & same & (np.abs(x) < 0.1)).sum()))
            cand = np.where(np.abs(y) <= 0.2 * np.abs(x))[0]; top = cand[np.argsort(-np.abs(x[cand]), kind="stable")][:20]
            out["top20_meas_large_enh_near0_meas_only"] = int((sm[top] & ~se[top]).sum())
            out["top20_meas_large_enh_near0_genes"] = ",".join(genes[i] for i in top)
            for g in GENES_SHOW:
                if g in genes:
                    i = genes.index(g)
                    out[f"gene_{g}"] = f"lfc_meas={x[i]:.3f} lfc_enh={y[i]:.3f} q_meas={qg['meas'][i]:.3g} q_enh={qg['enh'][i]:.3g}"
            pergene = pd.DataFrame(dict(gene=genes, lfc_meas=x, lfc_enh=y, p_meas=pg["meas"], p_enh=pg["enh"],
                                        q_meas=qg["meas"], q_enh=qg["enh"]))
            sl = np.array([K.retention(T["lfc_obs"][i], T["lfc_enh"][i], T["lfc_A"][i], T["lfc_B"][i])["slope_corr"] for i in range(n)])
            out["T3_null_median_slope_corr"] = float(np.nanmedian(sl))
            out["T3_P"] = K.emp_p(sl, out["T3_real_slope_corr"])[0]
            sl_raw = np.array([K.retention(T["lfc_obs"][i], T["lfc_enh"][i], T["lfc_A"][i], T["lfc_B"][i])["slope"] for i in range(n)])
            out["T3_null_median_slope"] = float(np.median(sl_raw))
            np.save(os.path.join(od, f"{label}_T3_null_slope_corr_ell{MAIN_ELL}.npy"), sl)
        if st in (MAIN, "grf_ell32", "unit_shuffle"):
            for dt, key in (("meas", "lfc_obs"), ("enh", "lfc_enh")):
                c = loo_counts(np.abs(T[key])); real_c = out[f"{st}_T2_{dt}"]
                out[f"{st}_calib_frac_any_{dt}"] = float((c >= 1).mean())
                out[f"{st}_calib_frac_ge_real_{dt}"] = float((c >= real_c).mean())
                np.save(os.path.join(od, f"{label}_{st}_heldout_counts_{dt}.npy"), c)
        log(f"[{label} {st}] n={n} done")
    if pergene is not None: pergene.to_csv(os.path.join(od, f"{label}_T2_per_gene_ell{MAIN_ELL}.tsv"), sep="\t", index=False)
    return out


def step_summary():
    od = os.path.join(CFG["out"], "results"); os.makedirs(od, exist_ok=True)
    new_dirs = [os.path.join(CFG["out"], "tasks")]
    old = summarize("old", CFG["old_task_dirs"], os.path.join(CFG["old_task_dirs"][0], "real.npz"), od)
    new = summarize("new", new_dirs, os.path.join(new_dirs[0], "real.npz"), od)
    new500 = summarize("new_oldseeds", new_dirs, os.path.join(new_dirs[0], "real.npz"), od, max_seed=GEN[MAIN_ELL][0]) if GEN else {}
    rc = json.load(open(os.path.join(new_dirs[0], "real_check.json")))
    for nm, d in (("old", old), ("new", new), ("new", new500)):
        if not d: continue
        d["sd_ratio_headline"] = rc["sd"][nm]["headline_ratio"]
        d["sd_ratio_median_gene_compartment"] = rc["sd"][nm]["median_ratio_gene_compartment"]
    letter = {  # numbers as printed in the letter (response_letter_12-17-2026_v21), for the old column check
        "sd_ratio_median_gene_compartment": 0.72, "grf_ell27_first500_MW_frac_enh_gt_meas": 0.034,
        "grf_ell27_first500_MW_frac_enh_lt_meas": 0.058, "unit_shuffle_MW_frac_any_DEG_meas": 0.02,
        "grf_ell27_MW_frac_any_DEG_meas": 0.08, "grf_ell64_MW_frac_any_DEG_meas": 0.80,
        "real_DEG_noLFC_meas": 115, "real_DEG_noLFC_enh": 254, "real_DEG_lfc0.1_meas": 91, "real_DEG_lfc0.1_enh": 158,
        "grf_ell27_first500_T1_gain_P": 0.017, "real_DEG_lfc0.25_meas": 38, "real_DEG_lfc0.25_enh": 24,
        "grf_ell27_T2_meas": 73, "grf_ell27_T2_enh": 167, "grf_ell32_T2_meas": 45, "grf_ell32_T2_enh": 116,
        "grf_ell64_T2_meas": 0, "grf_ell64_T2_enh": 0, "unit_shuffle_T2_meas": 104, "unit_shuffle_T2_enh": 223,
        "T2_enh_only": 119, "T2_enh_only_same_sign": 117, "T2_enh_only_meas_lt0p1": 68,
        "top20_meas_large_enh_near0_meas_only": 12, "T3_real_slope": 0.35, "T3_P": 0.59, "split_half_r": 0.991,
        "grf_ell27_calib_frac_any_meas": 0.0135, "grf_ell27_calib_frac_any_enh": 0.0165,
        "grf_ell32_calib_frac_any_meas": 0.0105, "grf_ell32_calib_frac_any_enh": 0.0155,
        "unit_shuffle_calib_frac_any_meas": 0.010, "unit_shuffle_calib_frac_any_enh": 0.010,
        "grf_ell27_calib_frac_ge_real_meas": 0.010, "grf_ell27_calib_frac_ge_real_enh": 0.0115}
    if SAMPLE != "P11": letter = {}   # the letter numbers above are P11's
    keys = list(dict.fromkeys(list(letter) + list(old) + list(new)))
    cols = dict(letter=letter, old=old, **({"new_oldseeds": new500} if GEN else {}), new=new)
    df = pd.DataFrame([dict(key=k, **{c: v.get(k, "") for c, v in cols.items()}) for k in keys])
    df.to_csv(os.path.join(od, "old_vs_new.tsv"), sep="\t", index=False)
    jdump(dict(old=old, new=new, new_oldseeds=new500, cfg=CFG, sample=SAMPLE), os.path.join(od, "old_vs_new.json"))
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 90); pd.set_option("display.max_rows", 200)
    print(df.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["check", "prep", "tasks", "task", "summary"])
    ap.add_argument("--spec", help="task: REAL or a label file")
    ap.add_argument("--index", type=int, help="task: line number (1-based) of OUT/tasks.txt")
    a = ap.parse_args()
    if a.step == "check": step_check()
    elif a.step == "prep": step_prep()
    elif a.step == "tasks": step_tasks()
    elif a.step == "task":
        spec = a.spec or open(os.path.join(CFG["out"], "tasks.txt")).read().split("\n")[a.index - 1].strip()
        step_task(spec)
    else: step_summary()


if __name__ == "__main__":
    main()
