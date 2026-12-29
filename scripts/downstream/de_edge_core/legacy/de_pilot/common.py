"""Shared pieces for the R1 #2 DE pilot, phase 2 (P11, measured-only depth x pseudobulk-size scan).

The METIS / DE functions come UNCHANGED from the original script, through the copy in ../de_null/
(revision_claude_run_de_metis_pseudobulk.py, imported by de_null_run.py). Nothing here writes to
the de_null cache: the cache is opened read-only and must match the gene list and superpixel count.
"""
import os, json, importlib.util
import numpy as np, pandas as pd, pyarrow.parquet as pq
from PIL import Image
from scipy.stats import mannwhitneyu
Image.MAX_IMAGE_PIXELS = None

HERE = os.path.dirname(os.path.abspath(__file__))
DN = os.path.join(os.path.dirname(HERE), "de_null")
_spec = importlib.util.spec_from_file_location("de_null_run", os.path.join(DN, "de_null_run.py"))
DNR = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(DNR)
M = DNR.M   # the original revision_claude_run_de_metis_pseudobulk module

F = "/project/pixel2gene/fuduan_data"
PREF = f"{F}/P11_full/"
PRED = f"{F}/P11_full/P11_predict_hipt_raw/filter_he_qc"
GENE_FILE = f"{PRED}/predict-gene-names.txt"
MASK_DIR = f"{F}/P11_Tumor_detection"
CACHE = "/project/pixel2gene/data_revision2/ACTIVE/de_null/cache"
OUT = "/project/pixel2gene/data_revision2/de_pilot"
UM_PER_SP = 8.0

# partitions: key -> (target, min_component); main = min_component 2000 for all sizes
PARTS = {"t4000_m2000": (4000, 2000), "t1000_m2000": (1000, 2000), "t250_m2000": (250, 2000),
         "t1000_m500": (1000, 500), "t250_m125": (250, 125)}
MAIN = ["t4000_m2000", "t1000_m2000", "t250_m2000"]
SENS = ["t1000_m500", "t250_m125"]

# depth tasks: (p, seed); seed is None for p = 1 (no draw)
TASKS = [(1.0, None), (0.5, 0), (0.25, 0)] + [(p, s) for p in (0.1, 0.05, 0.01) for s in (0, 1, 2)]
SEED_BASE = 20261215
CHUNK = 100   # genes per thinning chunk (fixes the random stream together with the seed)


def task_tag(p, s):
    return "p1" if s is None else f"p{p:g}_s{s}"


def thin_rng(p, s):
    return np.random.default_rng(np.random.SeedSequence([SEED_BASE, s, int(round(p * 10000))]))


def load_ro():
    """Superpixel set / order / genes exactly as the original main(); expression from the de_null cache (read only)."""
    edge = np.asarray(Image.open(os.path.join(MASK_DIR, "edge_mask_raw.png"))) > 0
    core = np.asarray(Image.open(os.path.join(MASK_DIR, "core_mask.png"))) > 0
    H, W = edge.shape
    region = np.full(H * W, "", dtype=object)
    region[edge.ravel()] = "edge"; region[core.ravel()] = "core"
    idx = np.where(region != "")[0]
    cnts_path = PREF + "cnts.parquet"; pred_dir = os.path.join(PRED, "cnts-super")
    genes = [g.strip() for g in open(GENE_FILE) if g.strip()]
    avail = set(pq.ParquetFile(cnts_path).schema_arrow.names)
    genes = [g for g in genes if g in avail and os.path.isfile(os.path.join(pred_dir, f"{g}.pickle"))]
    bc = pd.read_parquet(cnts_path, columns=[genes[0]]).index.astype(str)
    parts = np.array([b.split("_") for b in bc], dtype=np.int64)
    pos = np.full(H * W, -1, np.int64); pos[parts[:, 1] * W + parts[:, 0]] = np.arange(len(bc))
    cp_ = pos[idx]; m = cp_ >= 0
    idxM = idx[m]; regM = region[idxM]
    meta = json.load(open(os.path.join(CACHE, "meta.json")))
    assert meta["genes"] == genes and meta["n"] == int(idxM.size), "cache does not match gene list / superpixels"
    Xo = np.load(os.path.join(CACHE, "Xo.npy"), mmap_mode="r")
    Xe = np.load(os.path.join(CACHE, "Xe.npy"), mmap_mode="r")
    rows, cols = np.divmod(idxM, W)
    return dict(H=H, W=W, genes=genes, idxM=idxM, regM=regM, rows=rows, cols=cols, Xo=Xo, Xe=Xe)


def pb_sum(memb, n_pb, X):
    """Sum per unit, as the original (np.bincount with float64 weights, gene by gene)."""
    keep = memb >= 0; mk = memb[keep]; Xk = X[keep]
    out = np.zeros((n_pb, X.shape[1]))
    for j in range(X.shape[1]):
        out[:, j] = np.bincount(mk, weights=Xk[:, j].astype(np.float64), minlength=n_pb)
    return out


def norm(pb):
    """Original normalisation: CPM over the analysed genes, log2(CPM + 1)."""
    return np.log2(pb / (pb.sum(1, keepdims=True) + 1e-12) * 1e6 + 1.0)


def de_p(logcpm, e, c):
    """Same as M.de (two-sided Mann-Whitney, asymptotic, BH via M.bh) but also returns the raw P values."""
    G = logcpm.shape[1]; pv = np.ones(G)
    me, mc = logcpm[e], logcpm[c]
    for g in range(G):
        try:
            pv[g] = mannwhitneyu(me[:, g], mc[:, g], alternative="two-sided", method="asymptotic").pvalue
        except ValueError:
            pv[g] = 1.0
    return me.mean(0) - mc.mean(0), pv, M.bh(pv)


def within_sd(lc, e, c):
    """Median over genes x {edge, core} of the between-unit SD (ddof 0), as de_null sd_obs."""
    return float(np.median(np.r_[lc[e].std(0), lc[c].std(0)]))
