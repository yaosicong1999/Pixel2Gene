#!/usr/bin/env python
"""METIS balanced-graph-partition spatial pseudobulk edge-vs-core DE (observed vs enhanced).

Edge and core are partitioned INDEPENDENTLY into spatially contiguous pseudobulk units of
approximately equal superpixel count:
  1. binary masks M_E, M_C, restricted to the measured support (barcodes in cnts.parquet)
  2. 4-neighbour spatial adjacency graph per region; nodes = superpixels
  3. connected components; components < --min_component superpixels are EXCLUDED
  4. per component K_c = max(1, round(N_c / N_target))  (target size, not fixed K)
  5. pymetis.part_graph -> balanced node counts + minimal edge cut
  6. QC per pseudobulk: n, contiguity, area, centroid, bbox, and the size CV
  7. sum RAW counts within pseudobulk -> CPM -> log2 -> Wilcoxon edge vs core (BH-FDR)

Observed and enhanced reuse the IDENTICAL membership map. Physical-scale sensitivity is a
sweep over --targets. Results always print; tables/plots are best-effort under quota.
"""
import os, argparse, pickle
import numpy as np, pandas as pd, pyarrow.parquet as pq
from PIL import Image
from scipy.stats import mannwhitneyu, spearmanr, pearsonr
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import pymetis
Image.MAX_IMAGE_PIXELS = None
DATA_ROOT = "/home/<user>/fuduan_data"


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    r = np.minimum.accumulate((p[o] * n / (np.arange(n) + 1))[::-1])[::-1]
    out = np.empty(n); out[o] = np.clip(r, 0, 1); return out


def build_graph(rows, cols, W):
    """4-neighbour adjacency over the given superpixels. Returns CSR + pymetis adj lists."""
    n = rows.size
    flat = rows.astype(np.int64) * W + cols.astype(np.int64)
    order = np.argsort(flat); flat_s = flat[order]   # sorted position -> node id
    src, dst = [], []
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nb = (rows + dr).astype(np.int64) * W + (cols + dc).astype(np.int64)
        valid = (rows + dr >= 0) & (cols + dc >= 0) & (cols + dc < W)   # no row-wrap
        p = np.searchsorted(flat_s, nb)
        p_c = np.clip(p, 0, n - 1)
        hit = valid & (flat_s[p_c] == nb)
        src.append(np.where(hit)[0]); dst.append(order[p_c[hit]])
    src = np.concatenate(src); dst = np.concatenate(dst)
    A = csr_matrix((np.ones(src.size, np.int8), (src, dst)), shape=(n, n))
    A = ((A + A.T) > 0).astype(np.int8)
    return A


def metis_partition(A, n_nodes, target, min_comp):
    """Components -> per-component METIS partition. Returns membership (-1 = excluded)."""
    ncomp, comp = connected_components(A, directed=False)
    memb = -np.ones(n_nodes, np.int64); nxt = 0
    kept_comp = dropped = dropped_nodes = 0
    indptr, indices = A.indptr, A.indices
    for ci in range(ncomp):
        nodes = np.where(comp == ci)[0]
        if nodes.size < min_comp:
            dropped += 1; dropped_nodes += nodes.size; continue
        kept_comp += 1
        K = max(1, int(round(nodes.size / target)))
        if K == 1:
            memb[nodes] = nxt; nxt += 1; continue
        loc = -np.ones(n_nodes, np.int64); loc[nodes] = np.arange(nodes.size)
        adj = [loc[indices[indptr[v]:indptr[v + 1]]] for v in nodes]
        adj = [a[a >= 0].tolist() for a in adj]
        _, part = pymetis.part_graph(K, adjacency=adj)
        memb[nodes] = np.asarray(part, np.int64) + nxt; nxt += K
    return memb, nxt, kept_comp, dropped, dropped_nodes


def qc_table(memb, n_pb, rows, cols, A, region, um):
    recs = []
    for s in range(n_pb):
        sel = np.where(memb == s)[0]
        r, c = rows[sel], cols[sel]
        sub = A[sel][:, sel]
        nc, _ = connected_components(sub, directed=False)
        recs.append(dict(pseudobulk=s, region=region, n_superpixels=sel.size,
                         contiguous=(nc == 1), n_pieces=nc,
                         area_mm2=sel.size * um * um / 1e6,
                         centroid_row=float(r.mean()), centroid_col=float(c.mean()),
                         bbox_h_um=float((r.max() - r.min() + 1) * um),
                         bbox_w_um=float((c.max() - c.min() + 1) * um)))
    return pd.DataFrame(recs)


def de(logcpm, e, c):
    G = logcpm.shape[1]; pv = np.ones(G)
    me, mc = logcpm[e], logcpm[c]
    for g in range(G):
        try:
            pv[g] = mannwhitneyu(me[:, g], mc[:, g], alternative="two-sided",
                                 method="asymptotic").pvalue
        except ValueError:
            pv[g] = 1.0
    return me.mean(0) - mc.mean(0), bh(pv)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sample"); ap.add_argument("--pref", required=True)
    ap.add_argument("--pred_base", required=True); ap.add_argument("--gene_names_file", required=True)
    ap.add_argument("--targets", type=int, nargs="+", default=[4000, 6000, 8000])
    ap.add_argument("--min_component", type=int, default=2000)
    ap.add_argument("--lfc", type=float, default=0.1); ap.add_argument("--chunk", type=int, default=100)
    ap.add_argument("--um_per_sp", type=float, default=8.0)
    ap.add_argument("--out_dir", default=None)
    a = ap.parse_args()

    pref = a.pref.rstrip("/") + "/"; pred_dir = os.path.join(a.pred_base, "cnts-super")
    cnts_path = pref + "cnts.parquet"; md = os.path.join(DATA_ROOT, f"{a.sample}_Tumor_detection")
    out_dir = a.out_dir or os.path.join(md, "metis_pseudobulk")
    edge = np.asarray(Image.open(os.path.join(md, "edge_mask_raw.png"))) > 0
    core = np.asarray(Image.open(os.path.join(md, "core_mask.png"))) > 0
    H, W = edge.shape
    region = np.full(H * W, "", dtype=object)
    region[edge.ravel()] = "edge"; region[core.ravel()] = "core"
    idx = np.where(region != "")[0]

    genes = [g.strip() for g in open(a.gene_names_file) if g.strip()]
    avail = set(pq.ParquetFile(cnts_path).schema_arrow.names)
    genes = [g for g in genes if g in avail and os.path.isfile(os.path.join(pred_dir, f"{g}.pickle"))]
    G = len(genes); gidx = {g: j for j, g in enumerate(genes)}
    bc = pd.read_parquet(cnts_path, columns=[genes[0]]).index.astype(str)
    parts = np.array([b.split("_") for b in bc], dtype=np.int64)
    pos = np.full(H * W, -1, np.int64); pos[parts[:, 1] * W + parts[:, 0]] = np.arange(len(bc))
    cp_ = pos[idx]; m = cp_ >= 0
    idxM = idx[m]; regM = region[idxM]; cnts_pos_M = cp_[m]
    rows, cols = np.divmod(idxM, W)
    print(f"[{a.sample}] genes={G} | measured tumor superpixels={idxM.size} "
          f"(edge={int((regM=='edge').sum())} core={int((regM=='core').sum())})", flush=True)

    # ---- graphs (built once; reused for every target) ----
    graphs = {}
    for r in ("edge", "core"):
        sel = np.where(regM == r)[0]
        A = build_graph(rows[sel], cols[sel], W)
        nc, comp = connected_components(A, directed=False)
        sz = np.bincount(comp)
        graphs[r] = (sel, A)
        print(f"  [{r}] nodes={sel.size} edges={int(A.nnz/2)} components={nc} "
              f"(largest={sz.max()}, >= {a.min_component}: {int((sz>=a.min_component).sum())}, "
              f"excluded nodes={int(sz[sz<a.min_component].sum())})", flush=True)

    # ---- expression, loaded once ----
    Xo = np.empty((idxM.size, G), np.float32); Xe = np.empty((idxM.size, G), np.float32)
    for i in range(0, G, a.chunk):
        ch = genes[i:i + a.chunk]
        oM = pd.read_parquet(cnts_path, columns=ch).values[cnts_pos_M].astype(np.float32)
        for lj, g in enumerate(ch):
            gj = gidx[g]; Xo[:, gj] = oM[:, lj]
            Xe[:, gj] = np.asarray(pickle.load(open(os.path.join(pred_dir, f"{g}.pickle"), "rb")),
                                   np.float32).ravel()[idxM]
        print(f"  {min(i+a.chunk,G)}/{G} genes loaded", flush=True)

    try:
        os.makedirs(out_dir, exist_ok=True); can_write = True
    except OSError as err:
        print(f"[WARN] cannot create {out_dir} ({err}) -> print-only"); can_write = False

    summary = []
    for target in a.targets:
        memb_all = -np.ones(idxM.size, np.int64); pb_region = []; off = 0; qcs = []
        for r in ("edge", "core"):
            sel, A = graphs[r]
            memb, npb, kept, dropped, dnodes = metis_partition(A, sel.size, target, a.min_component)
            ok = memb >= 0
            memb_all[sel[ok]] = memb[ok] + off
            q = qc_table(memb, npb, rows[sel], cols[sel], A, r, a.um_per_sp)
            q["pseudobulk"] += off; qcs.append(q)
            pb_region += [r] * npb; off += npb
            print(f"  [target={target}] {r}: {npb} pseudobulks from {kept} components "
                  f"(excluded {dropped} components / {dnodes} superpixels)")
        qc = pd.concat(qcs, ignore_index=True)
        pb_region = np.array(pb_region); n_pb = off
        keep = memb_all >= 0
        e = pb_region == "edge"; c = pb_region == "core"
        n = qc.n_superpixels.values
        print(f"  [target={target}] pseudobulks: edge={int(e.sum())} core={int(c.sum())} | "
              f"size mean={n.mean():.0f} CV={n.std()/n.mean():.3f} "
              f"min={n.min()} max={n.max()} | within [0.8,1.2]x target: "
              f"{100*np.mean((n>=0.8*target)&(n<=1.2*target)):.0f}% | "
              f"contiguous: {int(qc.contiguous.sum())}/{n_pb} | "
              f"median area={np.median(qc.area_mm2):.2f} mm2 "
              f"(~{np.sqrt(np.median(qc.area_mm2))*1000:.0f} um across)", flush=True)

        pb_o = np.zeros((n_pb, G)); pb_p = np.zeros((n_pb, G))
        mk = memb_all[keep]
        for j in range(G):
            pb_o[:, j] = np.bincount(mk, weights=Xo[keep, j].astype(np.float64), minlength=n_pb)
            pb_p[:, j] = np.bincount(mk, weights=Xe[keep, j].astype(np.float64), minlength=n_pb)

        def norm(pb): return np.log2(pb / (pb.sum(1, keepdims=True) + 1e-12) * 1e6 + 1.0)
        lo, lp = norm(pb_o), norm(pb_p)
        fco, qo = de(lo, e, c); fce, qe = de(lp, e, c)
        deo = (qo < 0.05) & (np.abs(fco) >= a.lfc); dee = (qe < 0.05) & (np.abs(fce) >= a.lfc)
        ol = np.where(deo)[0]
        rho = spearmanr(fco, fce).correlation; pr = pearsonr(fco, fce)[0]
        sign = float((np.sign(fco) == np.sign(fce)).mean())
        dirp = float((np.sign(fco[ol]) == np.sign(fce[ol])).mean()) if ol.size else float("nan")
        ratio = float(np.median(np.abs(fce[ol]) / (np.abs(fco[ol]) + 1e-9))) if ol.size else float("nan")
        print("=" * 78)
        print(f"[{a.sample}] METIS pseudobulk DE  target={target} sp/unit  "
              f"({int(e.sum())} edge vs {int(c.sum())} core units, Wilcoxon, FDR<0.05 & |lfc|>={a.lfc})")
        print(f"  observed DE = {int(deo.sum())} (edge-up {int((deo&(fco>0)).sum())}, "
              f"core-up {int((deo&(fco<0)).sum())})   "
              f"enhanced DE = {int(dee.sum())} (edge-up {int((dee&(fce>0)).sum())}, "
              f"core-up {int((dee&(fce<0)).sum())})")
        print(f"  overlap: both={int((deo&dee).sum())} obs-only={int((deo&~dee).sum())} "
              f"enh-only={int((dee&~deo).sum())}")
        print(f"  concordance: Spearman={rho:.3f} Pearson={pr:.3f} sign={sign:.3f} | "
              f"obs-DE direction={dirp:.3f} effect-ratio={ratio:.2f}")
        print(f"  within-compartment SD (median over genes): "
              f"obs edge={np.median(lo[e].std(0)):.4f} core={np.median(lo[c].std(0)):.4f} | "
              f"enh edge={np.median(lp[e].std(0)):.4f} core={np.median(lp[c].std(0)):.4f}")
        print(f"  gate breakdown: obs q<0.05={int((qo<0.05).sum())} |lfc|>=0.1={int((np.abs(fco)>=0.1).sum())}"
              f" | enh q<0.05={int((qe<0.05).sum())} |lfc|>=0.1={int((np.abs(fce)>=0.1).sum())}")
        order = [j for j in np.argsort(-np.abs(fco)) if deo[j]][:15]
        if order:
            print("  top observed DE      obs_lfc   enh_lfc     enh_q  dir")
            for j in order:
                print(f"    {genes[j]:13s} {fco[j]:+9.3f} {fce[j]:+9.3f} {qe[j]:9.2e}  "
                      f"{'OK' if np.sign(fco[j])==np.sign(fce[j]) else 'X'}")
        print("=" * 78, flush=True)
        summary.append(dict(target=target, n_edge=int(e.sum()), n_core=int(c.sum()),
                            size_CV=float(n.std()/n.mean()), contiguous=int(qc.contiguous.sum()),
                            obs_DE=int(deo.sum()), enh_DE=int(dee.sum()),
                            shared=int((deo&dee).sum()), spearman=float(rho),
                            sign=float(sign), dir_pres=float(dirp), eff_ratio=float(ratio)))

        if can_write:
            try:
                qc.to_csv(os.path.join(out_dir, f"{a.sample}_pseudobulk_QC_target{target}.tsv"),
                          sep="\t", index=False)
                pd.DataFrame({"gene": genes, "log2FC_obs": fco, "q_obs": qo,
                              "log2FC_enh": fce, "q_enh": qe, "obs_DE": deo, "enh_DE": dee}
                             ).to_csv(os.path.join(out_dir, f"{a.sample}_DE_target{target}.tsv"),
                                      sep="\t", index=False)
                import matplotlib; matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                lab = -np.ones(H * W, np.int64); lab[idxM[keep]] = memb_all[keep]
                lab = lab.reshape(H, W).astype(float); lab[lab < 0] = np.nan
                rng = np.random.default_rng(0); perm = rng.permutation(n_pb)
                shown = np.where(np.isnan(lab), np.nan, perm[np.nan_to_num(lab, nan=0).astype(int)])
                fig, ax = plt.subplots(1, 2, figsize=(16, 7),
                                       gridspec_kw={"width_ratios": [2.2, 1]})
                ax[0].imshow(shown, cmap="tab20", interpolation="nearest")
                ax[0].set_title(f"{a.sample} METIS pseudobulks (target={target} sp)\n"
                                f"{int(e.sum())} edge + {int(c.sum())} core units")
                ax[0].axis("off")
                ax[1].hist(n[e], bins=20, alpha=.65, label=f"edge (n={int(e.sum())})")
                ax[1].hist(n[c], bins=20, alpha=.65, label=f"core (n={int(c.sum())})")
                ax[1].axvline(target, color="k", ls="--", label="target")
                ax[1].set_xlabel("superpixels per pseudobulk"); ax[1].set_ylabel("count")
                ax[1].set_title(f"size CV = {n.std()/n.mean():.3f}"); ax[1].legend()
                fig.tight_layout()
                fig.savefig(os.path.join(out_dir, f"{a.sample}_pseudobulk_map_target{target}.png"),
                            dpi=110)
                plt.close(fig)
                print(f"  [wrote QC/DE tables + map for target={target}]", flush=True)
            except OSError as err:
                print(f"  [WARN] write failed for target={target} ({err}); results printed above")

    s = pd.DataFrame(summary)
    print("=" * 78); print(f"[{a.sample}] TARGET-SIZE SENSITIVITY"); print(s.to_string(index=False))
    print("=" * 78, flush=True)
    if can_write:
        try:
            s.to_csv(os.path.join(out_dir, f"{a.sample}_target_sensitivity.tsv"), sep="\t", index=False)
            print(f"[outputs in {out_dir}]")
        except OSError as err:
            print(f"[WARN] summary not written ({err})")


if __name__ == "__main__":
    main()
