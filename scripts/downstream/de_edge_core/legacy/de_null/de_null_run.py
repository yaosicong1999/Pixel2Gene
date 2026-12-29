#!/usr/bin/env python
"""Random edge/core partitions through the unchanged METIS pseudobulk DE pipeline (R1, DE null).

The pipeline functions (build_graph, metis_partition, de, bh) are imported UNCHANGED from
revision_claude_run_de_metis_pseudobulk.py (copied verbatim next to this file; md5 recorded
in the README). The per-partition steps below follow that script's main() line by line:

  labels over the measured tumour superpixels (edge / core)
  -> 4-neighbour graph per region -> components < min_component dropped
  -> METIS per component, K = round(N_c / target)
  -> sum raw counts (observed) / predicted values (enhanced) per pseudobulk
  -> CPM -> log2(x + 1) -> two-sided Mann-Whitney (asymptotic) edge vs core per gene
  -> BH-FDR over genes -> DE = q < 0.05 and |log2FC| >= 0.1

Only the edge/core labels change between modes:
  real          the true labels (edge_mask_raw.png / core_mask.png); verified against the stored table
  grf           spatially structured null: a smooth Gaussian random field over the tumour bbox,
                thresholded so the pseudo-edge has exactly the real number of edge superpixels
  rotate        the real label map rotated (uniform angle) and translated about the tumour
                centroid; tumour superpixels mapped outside the original tumour are left out
  unit_shuffle  control: the REAL METIS units, their edge/core labels permuted (43 / 91 kept)

Expression of the measured tumour superpixels is cached once (npy) under --cache_dir.
"""
import os, sys, json, time, argparse, pickle, importlib.util, resource
import numpy as np, pandas as pd, pyarrow.parquet as pq
from PIL import Image
from scipy import ndimage as ndi
from scipy.stats import spearmanr
Image.MAX_IMAGE_PIXELS = None
HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "metis", os.path.join(HERE, "revision_claude_run_de_metis_pseudobulk.py"))
M = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(M)


def log(*x):
    print(*x, flush=True)


def maxrss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


# ------------------------------------------------------------------ data
def load(a):
    """Same superpixel set, ordering and gene filter as the original main()."""
    md = a.mask_dir
    edge = np.asarray(Image.open(os.path.join(md, "edge_mask_raw.png"))) > 0
    core = np.asarray(Image.open(os.path.join(md, "core_mask.png"))) > 0
    H, W = edge.shape
    region = np.full(H * W, "", dtype=object)
    region[edge.ravel()] = "edge"; region[core.ravel()] = "core"
    idx = np.where(region != "")[0]
    pref = a.pref.rstrip("/") + "/"; pred_dir = os.path.join(a.pred_base, "cnts-super")
    cnts_path = pref + "cnts.parquet"
    genes = [g.strip() for g in open(a.gene_names_file) if g.strip()]
    avail = set(pq.ParquetFile(cnts_path).schema_arrow.names)
    genes = [g for g in genes if g in avail and os.path.isfile(os.path.join(pred_dir, f"{g}.pickle"))]
    G = len(genes); gidx = {g: j for j, g in enumerate(genes)}
    bc = pd.read_parquet(cnts_path, columns=[genes[0]]).index.astype(str)
    parts = np.array([b.split("_") for b in bc], dtype=np.int64)
    pos = np.full(H * W, -1, np.int64); pos[parts[:, 1] * W + parts[:, 0]] = np.arange(len(bc))
    cp_ = pos[idx]; m = cp_ >= 0
    idxM = idx[m]; regM = region[idxM]; cnts_pos_M = cp_[m]
    os.makedirs(a.cache_dir, exist_ok=True)
    fo, fe = os.path.join(a.cache_dir, "Xo.npy"), os.path.join(a.cache_dir, "Xe.npy")
    fm = os.path.join(a.cache_dir, "meta.json")
    if os.path.isfile(fm) and json.load(open(fm)).get("genes") == genes \
            and json.load(open(fm)).get("n") == int(idxM.size):
        Xo = np.load(fo, mmap_mode="r"); Xe = np.load(fe, mmap_mode="r")
        log(f"[cache] loaded {fo} / {fe}")
    else:
        Xo = np.empty((idxM.size, G), np.float32); Xe = np.empty((idxM.size, G), np.float32)
        for i in range(0, G, 100):
            ch = genes[i:i + 100]
            oM = pd.read_parquet(cnts_path, columns=ch).values[cnts_pos_M].astype(np.float32)
            for lj, g in enumerate(ch):
                gj = gidx[g]; Xo[:, gj] = oM[:, lj]
                Xe[:, gj] = np.asarray(pickle.load(open(os.path.join(pred_dir, f"{g}.pickle"), "rb")),
                                       np.float32).ravel()[idxM]
            log(f"  {min(i + 100, G)}/{G} genes loaded")
        np.save(fo, Xo); np.save(fe, Xe)
        json.dump({"genes": genes, "n": int(idxM.size)}, open(fm, "w"))
    return dict(H=H, W=W, genes=genes, idxM=idxM, regM=regM, Xo=Xo, Xe=Xe)


# ------------------------------------------------------------------ pipeline (one partition)
def partition(lab, rows, cols, W, target, min_comp):
    """lab: array over measured tumour sp, values 'edge'/'core'/''. As in original main()."""
    memb_all = -np.ones(lab.size, np.int64); pb_region = []; off = 0; excl = {}
    for r in ("edge", "core"):
        sel = np.where(lab == r)[0]
        A = M.build_graph(rows[sel], cols[sel], W)
        memb, npb, kept, dropped, dnodes = M.metis_partition(A, sel.size, target, min_comp)
        ok = memb >= 0
        memb_all[sel[ok]] = memb[ok] + off
        pb_region += [r] * npb; off += npb; excl[r] = int(dnodes)
    return memb_all, np.array(pb_region), off, excl


def pseudobulk(memb_all, n_pb, Xo, Xe):
    keep = memb_all >= 0; mk = memb_all[keep]; G = Xo.shape[1]
    pb_o = np.zeros((n_pb, G)); pb_p = np.zeros((n_pb, G))
    Xok = np.asarray(Xo[keep]); Xek = np.asarray(Xe[keep])
    for j in range(G):
        pb_o[:, j] = np.bincount(mk, weights=Xok[:, j].astype(np.float64), minlength=n_pb)
        pb_p[:, j] = np.bincount(mk, weights=Xek[:, j].astype(np.float64), minlength=n_pb)
    norm = lambda pb: np.log2(pb / (pb.sum(1, keepdims=True) + 1e-12) * 1e6 + 1.0)
    return norm(pb_o), norm(pb_p)


def test(lo, lp, e, c, lfc):
    fco, qo = M.de(lo, e, c); fce, qe = M.de(lp, e, c)
    deo = (qo < 0.05) & (np.abs(fco) >= lfc); dee = (qe < 0.05) & (np.abs(fce) >= lfc)
    s = dict(n_edge_units=int(e.sum()), n_core_units=int(c.sum()),
             obs_DE=int(deo.sum()), enh_DE=int(dee.sum()), shared=int((deo & dee).sum()),
             obs_edge_up=int((deo & (fco > 0)).sum()), obs_core_up=int((deo & (fco < 0)).sum()),
             enh_edge_up=int((dee & (fce > 0)).sum()), enh_core_up=int((dee & (fce < 0)).sum()),
             obs_q05=int((qo < 0.05).sum()), enh_q05=int((qe < 0.05).sum()),
             spearman_lfc=float(spearmanr(fco, fce).correlation),
             sign_agree=float((np.sign(fco) == np.sign(fce)).mean()),
             sd_obs=float(np.median(np.r_[lo[e].std(0), lo[c].std(0)])),
             sd_enh=float(np.median(np.r_[lp[e].std(0), lp[c].std(0)])))
    s["diff_DE"] = s["enh_DE"] - s["obs_DE"]
    return s, (fco, qo, fce, qe, deo, dee)


# ------------------------------------------------------------------ label generators
def grf_labels(D, n_edge_target, ell, rng, rows, cols, T_sel):
    """Smooth noise (Gaussian kernel, sd = ell superpixels) over the tumour bbox, FFT-filtered;
    the n_edge_target lowest values among tumour sp become pseudo-edge, the rest pseudo-core."""
    r0, r1, c0, c1 = rows.min(), rows.max(), cols.min(), cols.max()
    pad = int(4 * ell)
    h, w = r1 - r0 + 1 + 2 * pad, c1 - c0 + 1 + 2 * pad
    z = rng.standard_normal((h, w))
    z = np.real(np.fft.ifft2(ndi.fourier_gaussian(np.fft.fft2(z), sigma=ell)))
    v = z[rows[T_sel] - r0 + pad, cols[T_sel] - c0 + pad]
    lab = np.full(rows.size, "", dtype=object)
    order = np.argsort(v, kind="stable")
    lt = np.full(T_sel.size, "core", dtype=object); lt[order[:n_edge_target]] = "edge"
    lab[T_sel] = lt
    return lab, {}


def rotate_labels(D, lbl_grid, rng, rows, cols, shift_frac):
    H, W = lbl_grid.shape
    r0, c0 = rows.mean(), cols.mean()
    th = rng.uniform(0, 2 * np.pi)
    tr = rng.uniform(-shift_frac, shift_frac, 2) * np.array([np.ptp(rows), np.ptp(cols)])
    dr, dc = rows - r0 - tr[0], cols - c0 - tr[1]
    sr = np.rint(np.cos(th) * dr + np.sin(th) * dc + r0).astype(int)
    sc = np.rint(-np.sin(th) * dr + np.cos(th) * dc + c0).astype(int)
    ok = (sr >= 0) & (sr < H) & (sc >= 0) & (sc < W)
    src = np.zeros(rows.size, np.int8); src[ok] = lbl_grid[sr[ok], sc[ok]]
    lab = np.where(src == 1, "edge", np.where(src == 2, "core", "")).astype(object)
    return lab, dict(theta_deg=float(np.degrees(th)), t_r=float(tr[0]), t_c=float(tr[1]),
                     coverage=float((src > 0).mean()))


def interface(lab, rows, cols, W):
    flat = rows.astype(np.int64) * W + cols
    o = np.argsort(flat); fs = flat[o]; n = 0
    for dr, dc in ((1, 0), (0, 1)):
        nb = (rows + dr).astype(np.int64) * W + (cols + dc)
        p = np.clip(np.searchsorted(fs, nb), 0, fs.size - 1); hit = fs[p] == nb
        j = o[p[hit]]; i = np.where(hit)[0]
        n += int((((lab[i] == "edge") & (lab[j] == "core")) |
                  ((lab[i] == "core") & (lab[j] == "edge"))).sum())
    return n


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    F = "/project/pixel2gene/fuduan_data"
    ap.add_argument("--mode", required=True, choices=["real", "grf", "rotate", "unit_shuffle"])
    ap.add_argument("--seeds", type=int, nargs=2, default=[0, 5], help="[start, stop)")
    ap.add_argument("--pref", default=f"{F}/P11_full")
    ap.add_argument("--pred_base", default=f"{F}/P11_full/P11_predict_hipt_raw/filter_he_qc")
    ap.add_argument("--gene_names_file",
                    default=f"{F}/P11_full/P11_predict_hipt_raw/filter_he_qc/predict-gene-names.txt")
    ap.add_argument("--mask_dir", default=f"{F}/P11_Tumor_detection")
    ap.add_argument("--ref_tsv", default=f"{F}/P11_Tumor_detection/metis_pseudobulk/P11_DE_target4000.tsv")
    ap.add_argument("--target", type=int, default=4000)
    ap.add_argument("--min_component", type=int, default=2000)
    ap.add_argument("--lfc", type=float, default=0.1)
    ap.add_argument("--ell", type=float, default=32.0, help="grf: kernel sd in superpixels")
    ap.add_argument("--shift_frac", type=float, default=0.15, help="rotate: max shift / bbox side")
    ap.add_argument("--min_coverage", type=float, default=0.0, help="rotate: reject below this")
    ap.add_argument("--cache_dir", default="/project/pixel2gene/data_revision2/de_null/cache")
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    t0 = time.time()
    D = load(a)
    W = D["W"]; rows, cols = np.divmod(D["idxM"], W); genes = D["genes"]
    log(f"[load] genes={len(genes)} tumour sp={D['idxM'].size} "
        f"(edge={int((D['regM']=='edge').sum())} core={int((D['regM']=='core').sum())}) "
        f"{time.time()-t0:.0f}s maxrss={maxrss_gb():.1f}GB")
    tag = f"{a.mode}" + (f"_ell{a.ell:g}" if a.mode == "grf" else "")
    recs = []; per_gene = {}

    if a.mode in ("real", "unit_shuffle"):
        t1 = time.time()
        memb, pbr, npb, excl = partition(D["regM"], rows, cols, W, a.target, a.min_component)
        lo, lp = pseudobulk(memb, npb, D["Xo"], D["Xe"])
        e0, c0 = pbr == "edge", pbr == "core"
        if a.mode == "real":
            s, (fco, qo, fce, qe, deo, dee) = test(lo, lp, e0, c0, a.lfc)
            s.update(seed=-1, excl_edge_sp=excl["edge"], excl_core_sp=excl["core"],
                     interface=interface(D["regM"], rows, cols, W), sec=time.time() - t1)
            recs.append(s)
            ref = pd.read_csv(a.ref_tsv, sep="\t")
            assert list(ref.gene) == genes
            chk = dict(max_dlfc=float(max(np.abs(fco - ref.log2FC_obs).max(), np.abs(fce - ref.log2FC_enh).max())),
                       max_dq=float(max(np.abs(qo - ref.q_obs).max(), np.abs(qe - ref.q_enh).max())),
                       obs_flags_equal=bool((deo == ref.obs_DE.values).all()),
                       enh_flags_equal=bool((dee == ref.enh_DE.values).all()))
            log("[real] verify vs", a.ref_tsv, chk)
            json.dump(chk, open(os.path.join(a.out_dir, "verify_vs_stored.json"), "w"), indent=1)
            pd.DataFrame({"gene": genes, "log2FC_obs": fco, "q_obs": qo, "log2FC_enh": fce,
                          "q_enh": qe, "obs_DE": deo, "enh_DE": dee}).to_csv(
                os.path.join(a.out_dir, "P11_DE_target4000_rerun.tsv"), sep="\t", index=False)
            for nm, f in (("obs", deo), ("enh", dee)):
                open(os.path.join(a.out_dir, f"{nm}_DE_genes.txt"), "w").write(
                    "\n".join(np.array(genes)[f]) + "\n")
            # pseudobulk log2CPM of the real partition (units x genes), for the dispersion analysis
            np.savez_compressed(os.path.join(a.out_dir, "real_pseudobulk_log2cpm.npz"),
                                log2cpm_obs=lo, log2cpm_enh=lp, unit_region=pbr, genes=np.array(genes))
        else:
            log(f"[unit_shuffle] real units: edge={int(e0.sum())} core={int(c0.sum())} "
                f"({time.time()-t1:.0f}s)")
            perms = {}
            for sd in range(*a.seeds):
                t1 = time.time(); rng = np.random.default_rng(sd)
                pr = rng.permutation(pbr); e, c = pr == "edge", pr == "core"
                s, (fco, qo, fce, qe, deo, dee) = test(lo, lp, e, c, a.lfc)
                s.update(seed=sd, ell=np.nan, real_edge_unit_frac=float((e & e0).sum() / e.sum()),
                         sec=time.time() - t1); recs.append(s)
                perms[sd] = (pr == "edge")
                per_gene[sd] = np.stack([fco, qo, fce, qe]).astype(np.float32)
                log(f"  seed={sd} obs_DE={s['obs_DE']} enh_DE={s['enh_DE']} {s['sec']:.1f}s")
    else:
        lbl_grid = np.zeros((D["H"], W), np.int8)
        lbl_grid[rows[D["regM"] == "edge"], cols[D["regM"] == "edge"]] = 1
        lbl_grid[rows[D["regM"] == "core"], cols[D["regM"] == "core"]] = 2
        T_sel = np.arange(rows.size); n_edge = int((D["regM"] == "edge").sum())
        real_edge = D["regM"] == "edge"; packed = {}
        for sd in range(*a.seeds):
            t1 = time.time(); rng = np.random.default_rng(sd)
            if a.mode == "grf":
                lab, extra = grf_labels(D, n_edge, a.ell, rng, rows, cols, T_sel)
            else:
                while True:
                    lab, extra = rotate_labels(D, lbl_grid, rng, rows, cols, a.shift_frac)
                    if extra["coverage"] >= a.min_coverage: break
            tg = time.time() - t1
            memb, pbr, npb, excl = partition(lab, rows, cols, W, a.target, a.min_component)
            tp = time.time() - t1 - tg
            lo, lp = pseudobulk(memb, npb, D["Xo"], D["Xe"])
            e, c = pbr == "edge", pbr == "core"
            s, (fco, qo, fce, qe, deo, dee) = test(lo, lp, e, c, a.lfc)
            s.update(seed=sd, n_edge_sp=int((lab == "edge").sum()), n_core_sp=int((lab == "core").sum()),
                     excl_edge_sp=excl["edge"], excl_core_sp=excl["core"],
                     interface=interface(lab, rows, cols, W),
                     ell=a.ell if a.mode == "grf" else np.nan,
                     real_edge_overlap=float((real_edge & (lab == "edge")).sum() / max(1, (lab == "edge").sum())),
                     pe_centroid_row=float(rows[lab == "edge"].mean()),
                     pe_centroid_col=float(cols[lab == "edge"].mean()),
                     sec_labels=tg, sec_metis=tp, sec=time.time() - t1, **extra)
            recs.append(s); per_gene[sd] = np.stack([fco, qo, fce, qe]).astype(np.float32)
            # labels over the measured tumour sp (row-major order of idxM), bit-packed
            packed[sd] = (np.packbits(lab == "edge"), np.packbits(lab == "core"))
            log(f"  seed={sd} units e/c={s['n_edge_units']}/{s['n_core_units']} "
                f"obs_DE={s['obs_DE']} enh_DE={s['enh_DE']} shared={s['shared']} "
                f"{s['sec']:.1f}s (labels {tg:.1f}s, metis {tp:.1f}s) maxrss={maxrss_gb():.1f}GB")

    df = pd.DataFrame(recs)
    stem = os.path.join(a.out_dir, f"summary_{tag}_seeds{a.seeds[0]}-{a.seeds[1]}")
    if a.mode == "real":
        stem = os.path.join(a.out_dir, "summary_real")
    df.to_csv(stem + ".tsv", sep="\t", index=False)
    if a.mode in ("grf", "rotate") and packed:
        np.savez_compressed(stem.replace("summary_", "labels_") + ".npz", seeds=np.array(list(packed)),
                            n_sp=rows.size, is_edge_packed=np.stack([v[0] for v in packed.values()]),
                            is_core_packed=np.stack([v[1] for v in packed.values()]))
    if a.mode == "unit_shuffle" and perms:
        np.savez_compressed(stem.replace("summary_", "perms_") + ".npz", seeds=np.array(list(perms)),
                            unit_is_edge=np.stack(list(perms.values())), real_unit_region=pbr)
    if per_gene:
        np.savez_compressed(stem.replace("summary_", "pergene_") + ".npz",
                            seeds=np.array(list(per_gene)), genes=np.array(genes),
                            stats=np.stack(list(per_gene.values())),
                            stat_names=np.array(["log2FC_obs", "q_obs", "log2FC_enh", "q_enh"]))
    pd.set_option("display.width", 250)
    log(df.to_string(index=False))
    log(f"[done] total {time.time()-t0:.0f}s maxrss={maxrss_gb():.1f}GB")


if __name__ == "__main__":
    main()
