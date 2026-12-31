#!/usr/bin/env python
"""
Build TRUE (ground-truth) superpixel-level expression pickles from pixel-level
cnts.parquet + locs, laid out on the same superpixel grid as the predicted
cnts-super/<GENE>.pickle files, so truth and prediction sit side by side.

Convention (verified on P11_full):
  * cnts.parquet is row-aligned to locs.tsv; barcode == "{x//16}_{y//16}".
  * each barcode maps to a UNIQUE superpixel cell (no collisions), so the true
    value at cell (row=y//16, col=x//16) is just that row's raw count.
  * grid shape == mask-small-hs.png == predicted pickle shape (e.g. 1536x3104).

Output: <out_dir>/<GENE>.pickle, an (H, W) array (float16 by default) with the
raw count at each MEASURED superpixel cell (real zeros kept) and NaN where no
bin was captured. Directly comparable, cell for cell, to the predictions.
"""

import os
import argparse
import pickle
import numpy as np
import pandas as pd
from PIL import Image

Image.MAX_IMAGE_PIXELS = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pref", required=True, help="dataset dir with cnts.parquet, locs.tsv, mask-small-hs.png")
    ap.add_argument("--gene_names_file", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--ref_pickle", default=None,
                    help="a predicted <GENE>.pickle to assert identical grid shape (optional).")
    ap.add_argument("--mask_file", default="mask-small-hs.png")
    ap.add_argument("--cnts_file", default="cnts.parquet")
    ap.add_argument("--from_locs", action="store_true",
                    help="Derive superpixel row/col from locs.tsv (y//sp, x//sp) instead of "
                         "parsing the cnts barcode. Use for VisiumHD barcodes like "
                         "'s_008um_<col>_<row>-1' that do NOT encode the small-grid cell. "
                         "Collided cells (>1 bin sharing a superpixel) are dropped, matching "
                         "utils.remove_duplicate_locs.")
    ap.add_argument("--locs_file", default="locs.tsv")
    ap.add_argument("--superpixel_size", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=100, help="genes read per parquet pass.")
    ap.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    args = ap.parse_args()

    pref = args.pref if args.pref.endswith("/") else args.pref + "/"
    dt = np.dtype(args.dtype)
    os.makedirs(args.out_dir, exist_ok=True)

    genes = [g.strip() for g in open(args.gene_names_file) if g.strip()]
    print(f"genes requested: {len(genes)}")

    # --- grid shape ---
    H, W = np.array(Image.open(pref + args.mask_file)).shape[:2]
    print(f"superpixel grid (H,W) from mask: ({H}, {W})")
    if args.ref_pickle:
        rs = np.asarray(pickle.load(open(args.ref_pickle, "rb"))).shape
        assert tuple(rs) == (H, W), f"ref pickle shape {rs} != mask grid {(H, W)}"
        print(f"ref predicted pickle shape matches: {rs}")

    cnts_path = pref + args.cnts_file
    sp = args.superpixel_size

    # row/col of each measured bin on the small superpixel grid, plus the row
    # positions (into cnts) that survive. `keep` selects finite, non-collided bins.
    if args.from_locs:
        # --- derive row/col from locs.tsv (y//sp, x//sp), drop collided cells ---
        locs_df = pd.read_csv(pref + args.locs_file, sep="\t", index_col=0)
        idx_ref = pd.read_parquet(cnts_path, columns=[genes[0]]).index.astype(str)
        assert (locs_df.index.astype(str).values == idx_ref.values).all(), \
            "locs.tsv index does not match cnts.parquet row order"

        rc = np.stack([locs_df["y"].values, locs_df["x"].values], axis=-1) // sp
        row_all, col_all = rc[:, 0], rc[:, 1]
        inb = (row_all >= 0) & (row_all < H) & (col_all >= 0) & (col_all < W)

        # drop superpixel cells hit by >1 bin (matches utils.remove_duplicate_locs)
        uniq, first_idx, counts = np.unique(rc[inb], axis=0, return_index=True, return_counts=True)
        inb_pos = np.where(inb)[0]
        keep_pos = np.sort(inb_pos[first_idx[counts == 1]])   # positions into cnts rows

        row = row_all[keep_pos]
        col = col_all[keep_pos]
        n_collide = int((counts > 1).sum())
        print(f"from_locs: {len(row_all)} bins | in-bounds {int(inb.sum())} | "
              f"collided cells dropped {n_collide} | kept measured cells {len(keep_pos)}")
    else:
        # --- parse row/col from cnts barcode index (== x//16_y//16) ---
        idx_ref = pd.read_parquet(cnts_path, columns=[genes[0]]).index.astype(str)
        parts = np.array([b.split("_") for b in idx_ref], dtype=np.int64)
        col = parts[:, 0]          # x // 16
        row = parts[:, 1]          # y // 16
        keep_pos = np.arange(len(row))
    assert row.max() < H and col.max() < W, "grid cells exceed mask shape"
    print(f"measured cells: {len(row)} | row range [{row.min()},{row.max()}] col [{col.min()},{col.max()}]")

    # --- missing genes ---
    import pyarrow.parquet as pq
    avail = set(pq.ParquetFile(cnts_path).schema_arrow.names)
    missing = [g for g in genes if g not in avail]
    genes = [g for g in genes if g in avail]
    if missing:
        print(f"WARNING: {len(missing)} genes absent in cnts.parquet, skipped: {missing[:10]}")

    n_done = 0
    for i in range(0, len(genes), args.chunk):
        chunk = genes[i:i + args.chunk]
        df = pd.read_parquet(cnts_path, columns=chunk)
        # sanity: same row order as reference index
        assert len(df) == len(idx_ref) and df.index[0] == idx_ref[0] and df.index[-1] == idx_ref[-1], \
            "cnts row order changed between reads"
        for g in chunk:
            arr = np.full((H, W), np.nan, dtype=dt)
            arr[row, col] = df[g].values[keep_pos].astype(dt)
            with open(os.path.join(args.out_dir, f"{g}.pickle"), "wb") as f:
                pickle.dump(arr, f)
            n_done += 1
        print(f"  {n_done}/{len(genes)} genes written", flush=True)

    print(f"\nDONE. {n_done} true-superpixel pickles ({args.dtype}) in: {args.out_dir}")


if __name__ == "__main__":
    main()
