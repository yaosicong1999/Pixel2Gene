"""Shared pieces for the R1 #2 key tests (T1 DEG gain, T2 per-gene spatial permutation, T3 fold-change retention).

Data loading, METIS partitioning and the DE test come UNCHANGED from the pilot / de_null code:
  ../de_pilot/common.py  (load_ro, norm, thin_rng, CHUNK, SEED_BASE)
  ../de_null/de_null_run.py (partition; imports revision_claude_run_de_metis_pseudobulk.py -> M.de, M.bh)
The de_null cache and outputs are opened read only.
"""
import os, sys, json
import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "de_pilot"))
import common as C           # noqa: E402  (pilot module)
DNR = C.DNR; M = C.M

DE_NULL = "/project/pixel2gene/data_revision2/ACTIVE/de_null"
OUT = "/project/pixel2gene/data_revision2/de_key_tests"
HALF_A = os.path.join(OUT, "cache", "Xo_half_A_p0.5_s0.npy")   # Binomial(count, 0.5), uint8
TARGET, MIN_COMP = 4000, 2000

# null settings: name -> (label dir under DE_NULL, ell or None, n)
SETTINGS = {"grf_ell27": ("null_grf_ell27", 27, 500), "grf_ell16": ("null_grf_ell16", 16, 200),
            "grf_ell32": ("null_grf_ell32", 32, 200), "grf_ell64": ("null_grf_ell64", 64, 200),
            "unit_shuffle": ("null_unit_shuffle", None, 500)}
MAIN_NULL = "grf_ell27"

# T1 decision rules (fixed in advance): name -> (q cut, |log2FC| cut)
RULES = {"q05": (0.05, 0.0), "q05_lfc0.1": (0.05, 0.1), "q05_lfc0.25": (0.05, 0.25),
         "q05_lfc0.5": (0.05, 0.5), "q01_lfc0.1": (0.01, 0.1)}
ORIG_RULE = "q05_lfc0.1"
TOPN = 100  # T3 sensitivity: genes with the largest |log2FC_meas| in that partition


def grf_label_files(setting):
    d = os.path.join(DE_NULL, SETTINGS[setting][0])
    fs = [f for f in os.listdir(d) if f.startswith("labels_") and f.endswith(".npz")]
    return sorted((os.path.join(d, f) for f in fs), key=lambda f: int(f.split("seeds")[1].split("-")[0]))


def unpack_labels(npz, i):
    n = int(npz["n_sp"])
    e = np.unpackbits(npz["is_edge_packed"][i])[:n].astype(bool)
    c = np.unpackbits(npz["is_core_packed"][i])[:n].astype(bool)
    lab = np.full(n, "", dtype=object); lab[e] = "edge"; lab[c] = "core"
    return lab


def indicator(memb, n_pb):
    """Sparse unit x superpixel 0/1 matrix (float64); superpixels with memb < 0 are left out."""
    keep = np.where(memb >= 0)[0]
    return sp.csr_matrix((np.ones(keep.size), (memb[keep], keep)), shape=(n_pb, memb.size))


def unit_sums(S, X, chunk=100):
    """S @ X in float64, gene chunk by gene chunk (X may be a float32 / uint8 array or memmap)."""
    out = np.zeros((S.shape[0], X.shape[1]))
    for i in range(0, X.shape[1], chunk):
        out[:, i:i + chunk] = S @ np.asarray(X[:, i:i + chunk], dtype=np.float64)
    return out


def lfc(lc, e, c):
    return lc[e].mean(0) - lc[c].mean(0)


def retention(x, y, xa, xb):
    """T3 statistics over a gene set.
    x  measured log2FC (full depth), y enhanced log2FC; xa, xb measured log2FC of the two binomial halves.
    (a) OLS slope of y on x (with intercept) = cov(x, y) / var(x)
    (b) Pearson r(x, y)
    (c) slope / lambda, lambda = reliability of x = var(true x) / var(observed x), estimated as the
        Spearman-Brown-corrected split-half correlation: r_h = Pearson(xa, xb), lambda = 2 r_h / (1 + r_h).
    """
    x = np.asarray(x, float); y = np.asarray(y, float)
    vx = x.var(); cxy = ((x - x.mean()) * (y - y.mean())).mean()
    slope = cxy / vx
    r = cxy / np.sqrt(vx * y.var())
    rh = np.corrcoef(xa, xb)[0, 1]
    lam = 2 * rh / (1 + rh)
    return dict(slope=slope, pearson=r, r_half=rh, lam=lam, slope_corr=slope / lam if lam > 0 else np.nan)


def emp_p(null, real):
    """One-sided empirical P = (k + 1) / (n + 1), k = #null >= real (NaN nulls dropped and counted separately)."""
    null = np.asarray(null, float); ok = np.isfinite(null)
    k = int((null[ok] >= real).sum()); n = int(ok.sum())
    return (k + 1) / (n + 1), k, n


def jdump(obj, path):
    def conv(o):
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, np.ndarray): return o.tolist()
        if isinstance(o, (np.bool_,)): return bool(o)
        raise TypeError(type(o))
    json.dump(obj, open(path, "w"), indent=1, default=conv)


# ------------------------------------------------------------------ phase 2: several samples
F = "/project/pixel2gene/fuduan_data"
SAMPLES = {
    "P11": dict(pref=f"{F}/P11_full/", pred=f"{F}/P11_full/P11_predict_hipt_raw/filter_he_qc",
                mask=f"{F}/P11_Tumor_detection", cache=f"{DE_NULL}/cache",
                ref=f"{DE_NULL}/real_phase2/P11_DE_target4000_rerun.tsv", half_a=HALF_A,
                out=os.path.join(OUT, "phase2", "P11")),
    "P24": dict(pref=f"{F}/P24/", pred=f"{F}/P24/exp1_P24_predict_hipt_raw/exp1",
                mask=f"{F}/P24_Tumor_detection", cache=os.path.join(OUT, "cache_P24"),
                ref=f"{F}/P24_Tumor_detection/metis_pseudobulk/P24_DE_target4000.tsv",
                half_a=os.path.join(OUT, "cache_P24", "Xo_half_A_p0.5_s0.npy"), out=os.path.join(OUT, "phase2", "P24")),
    "P21": dict(pref=f"{F}/P21/", pred=f"{F}/P21/exp1_P21_predict_hipt_raw/exp1",
                mask=f"{F}/P21_Tumor_detection", cache=os.path.join(OUT, "cache_P21"), ref=None,
                half_a=os.path.join(OUT, "cache_P21", "Xo_half_A_p0.5_s0.npy"), out=os.path.join(OUT, "phase2", "P21")),
}


def load_sample(sample):
    """P11: the pilot loader (de_null cache, read only). Others: de_null_run.load unchanged, cache under OUT
    (built on first use). Returns the same keys as C.load_ro."""
    if sample == "P11":
        return C.load_ro()
    import argparse as _ap, pickle as _pk
    from PIL import Image as _Im
    s = SAMPLES[sample]
    gfile = os.path.join(s["pred"], "predict-gene-names.txt")
    g0 = [g.strip() for g in open(gfile) if g.strip()][0]
    shp_pred = np.asarray(_pk.load(open(os.path.join(s["pred"], "cnts-super", f"{g0}.pickle"), "rb"))).shape
    shp_mask = np.asarray(_Im.open(os.path.join(s["mask"], "edge_mask_raw.png"))).shape
    assert shp_pred == shp_mask, f"{sample}: prediction grid {shp_pred} != mask grid {shp_mask}"
    ns = _ap.Namespace(pref=s["pref"], pred_base=s["pred"], gene_names_file=gfile, mask_dir=s["mask"], cache_dir=s["cache"])
    D = DNR.load(ns)
    D["rows"], D["cols"] = np.divmod(D["idxM"], D["W"])
    return D


def mask_provenance(sample):
    """edge_mask_raw vs the union of inner_r1..r5 rings; edge/core overlap; pixel counts."""
    from PIL import Image as _Im
    d = SAMPLES[sample]["mask"]
    rd = lambda f: np.asarray(_Im.open(os.path.join(d, f))) > 0
    e, c = rd("edge_mask_raw.png"), rd("core_mask.png")
    out = dict(mask_dir=d, edge_px=int(e.sum()), core_px=int(c.sum()), edge_core_overlap_px=int((e & c).sum()))
    rings = [f"inner_r{i}_mask.png" for i in range(1, 6)]
    if all(os.path.isfile(os.path.join(d, f)) for f in rings):
        u = np.zeros_like(e)
        for f in rings: u |= rd(f)
        out["edge_eq_union_inner_r1_r5"] = bool((u == e).all()); out["edge_vs_union_diff_px"] = int((u != e).sum())
    return out
