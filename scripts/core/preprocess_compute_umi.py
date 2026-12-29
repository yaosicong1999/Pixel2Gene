import argparse
import os
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from utils import (
    load_locs,
    remove_duplicate_locs,
    save_pickle,
    load_mask
)
from repro_config import pin_threads


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("pref", type=str)
    parser.add_argument("--batch_size", type=int, default=100000)
    parser.add_argument("--out", type=str, default=None)
    return parser.parse_args()


def main():
    args = get_args()
    pin_threads()   # after all imports: thread pools of this process = repro_config.sh (logged)
    pref = args.pref
    batch_size = args.batch_size

    out_path = args.out if args.out else f"{pref}umi.pickle"

    # -----------------------------
    # Load locs
    # -----------------------------
    print("Loading locs...")
    locs_df = load_locs(pref)

    print("Original locs shape:", locs_df.shape)

    # -----------------------------
    # Remove duplicates
    # -----------------------------
    locs_df, _, unique_row_indices = remove_duplicate_locs(locs_df, locs_df.copy())
    print("After duplicate removal:", locs_df.shape)

    idx = np.sort(unique_row_indices.astype(int))
    print("Number of target rows:", len(idx))

    # -----------------------------
    # Compute UMI
    # -----------------------------
    umi = []

    if os.path.isfile(f"{pref}cnts.parquet"):
        print("Using parquet (batch mode)...")
        pq_file = pq.ParquetFile(f"{pref}cnts.parquet")
        # iter_batches().to_pandas() keeps a stored index (e.g. spot barcodes) as an ordinary column; drop it
        meta = pq_file.schema_arrow.pandas_metadata or {}
        index_cols = [c for c in meta.get("index_columns", []) if isinstance(c, str)]
        
        # Rows are located by each batch's actual start row: a parquet batch can hold fewer than
        # batch_size rows (row-group boundaries), and then batch_i * batch_size would be wrong.
        start = 0
        for batch_i, batch in enumerate(
            pq_file.iter_batches(batch_size=batch_size)
        ):
            n = batch.num_rows
            rows = idx[(idx >= start) & (idx < start + n)]
            start += n
            if rows.size == 0:
                continue
            df = batch.to_pandas().drop(columns=index_cols, errors="ignore")
            if batch_i == 0:
                non_num = [c for c in df.columns if not np.issubdtype(df[c].dtype, np.number)]
                if non_num:
                    raise SystemExit(f"cnts.parquet has non-numeric columns {non_num[:5]}: store spot ids as the index")
            local_rows = rows - (start - n)
            df = df.iloc[local_rows, :]
            print(f"Batch {batch_i}: {df.shape}")
            umi.extend(df.sum(axis=1).values.tolist())
    
    elif os.path.isfile(f"{pref}cnts.tsv"):
        print("Using TSV (full load)...")
        cnts = pd.read_csv(f"{pref}cnts.tsv", sep="\t", index_col=0)
        cnts = cnts.iloc[idx, :]
        umi = cnts.sum(axis=1).values.tolist()
    
    else:
        raise ValueError("cnts file not found")

    umi = np.array(umi)
    print("UMI computed.")
    print("Length:", len(umi))
    print("Min:", umi.min(), "Max:", umi.max())
    print("Zero count:", np.sum(umi == 0))
    
    mat_small_shape = load_mask(pref+'mask-small-locs.png').shape
    mat_small = np.full((mat_small_shape[0], mat_small_shape[1]), np.nan)
    ys = locs_df["y"].values.astype(int)
    xs = locs_df["x"].values.astype(int)
    assert len(ys) == len(umi)
    mat_small[ys, xs] = umi
    
    # -----------------------------
    # Save
    # -----------------------------
    save_pickle(umi, out_path)
    print(f"Saved to {out_path}")
    save_pickle(mat_small, out_path.replace("umi.pickle", "umi_matrix_small.pickle"))


if __name__ == "__main__":
    main()