"""Matched-size random training mask, the control arm of the quality-filtering ablation.

For every QC cluster, draws at random (fixed seed) as many superpixels from the tissue mask as the UMI-filtered QC
mask keeps in that cluster. The result has the same size and the same per-cluster composition as the QC mask, but
ignores UMI counts. Revision 1: preprocess_exp2_contour_only_matched.py ("contour only, matched size"), which took
the per-cluster counts from a CSV; here they are counted from the QC mask itself.

    python preprocess_random_matched_mask.py --qc_mask S/mask-small-qc_umi.png --tissue_mask S/mask-small-locs_hs.png \
        --labels S/qc_clusters/labels_all.pickle --out_mask S/mask-small-qc.png --seed 0
"""
import argparse
import numpy as np
import pandas as pd

from utils import load_mask, load_pickle, save_image


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--qc_mask", required=True, help="UMI-filtered QC mask whose per-cluster sizes are matched")
    p.add_argument("--tissue_mask", required=True, help="candidates: the tissue mask the QC filter started from")
    p.add_argument("--labels", required=True, help="QC cluster labels (labels_all.pickle)")
    p.add_argument("--out_mask", required=True)
    p.add_argument("--out_summary", default=None, help="per-cluster counts (default: <out_mask>.summary.csv)")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main():
    a = get_args()
    qc = load_mask(a.qc_mask)
    tissue = load_mask(a.tissue_mask)
    labels = load_pickle(a.labels)
    assert qc.shape == tissue.shape == labels.shape, (qc.shape, tissue.shape, labels.shape)
    assert not (qc & ~tissue).any(), "QC mask is not inside the tissue mask"
    rng = np.random.default_rng(a.seed)
    out = np.zeros(qc.shape, dtype=bool)
    rows = []
    for cl in np.unique(labels[tissue]):
        cand = tissue & (labels == cl)
        n_target = int((qc & (labels == cl)).sum())
        ys, xs = np.where(cand)
        idx = rng.choice(len(ys), size=n_target, replace=False)
        out[ys[idx], xs[idx]] = True
        overlap = int((out & qc & (labels == cl)).sum())
        rows.append(dict(cluster=int(cl), n_tissue=len(ys), n_qc=n_target, n_random=n_target, overlap_with_qc=overlap))
    df = pd.DataFrame(rows)
    save_image(out.astype(np.uint8) * 255, a.out_mask)
    df.to_csv(a.out_summary or a.out_mask + ".summary.csv", index=False)
    print(f"random matched mask: {int(out.sum())} superpixels (QC mask {int(qc.sum())}, tissue {int(tissue.sum())}), "
          f"overlap with QC mask {int((out & qc).sum())}")


if __name__ == "__main__":
    main()
