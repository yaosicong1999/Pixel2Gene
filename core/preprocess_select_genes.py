import argparse
import os
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from utils import load_locs, read_lines, write_lines, remove_duplicate_locs
from repro_config import cfg, pin_threads


def ensure_parquet_exists(pref, batch_size=100000):
    parquet_path = f"{pref}cnts.parquet"
    tsv_path = f"{pref}cnts.tsv"

    if os.path.isfile(parquet_path):
        print("Found parquet:", parquet_path)
        return

    if not os.path.isfile(tsv_path):
        raise ValueError("Neither cnts.parquet nor cnts.tsv found")

    print("Parquet not found. Converting TSV → Parquet...")
    print("TSV:", tsv_path)

    import pyarrow as pa
    import pyarrow.parquet as pq

    first_chunk = True
    writer = None

    for i, chunk in enumerate(pd.read_csv(tsv_path, sep="\t", chunksize=batch_size)):
        print(f"Processing TSV chunk {i}, shape={chunk.shape}")

        table = pa.Table.from_pandas(chunk)

        if first_chunk:
            writer = pq.ParquetWriter(parquet_path, table.schema)
            first_chunk = False

        writer.write_table(table)

    if writer:
        writer.close()

    print("Saved parquet:", parquet_path)
    
def compute_gene_stats_batch(pref, row_indices, batch_size=100000):
    if not os.path.isfile(f"{pref}cnts.parquet"):
        raise ValueError("Batch mode currently expects cnts.parquet")

    row_indices = np.sort(row_indices.astype(int))
    pq_file = pq.ParquetFile(f"{pref}cnts.parquet")

    gene_names = None
    gene_sum = None
    gene_sumsq = None
    n_total = 0

    ptr = 0
    global_start = 0

    for batch_i, batch in enumerate(pq_file.iter_batches(batch_size=batch_size)):
        df = batch.to_pandas()
        n_batch = df.shape[0]
        global_end = global_start + n_batch

        # rows that fall into this actual parquet batch
        while ptr < len(row_indices) and row_indices[ptr] < global_start:
            ptr += 1

        ptr_start = ptr
        while ptr < len(row_indices) and row_indices[ptr] < global_end:
            ptr += 1

        rows_this_batch = row_indices[ptr_start:ptr]

        if len(rows_this_batch) == 0:
            global_start = global_end
            continue

        local_rows = rows_this_batch - global_start

        df = df.iloc[local_rows, :]

        # remove non-numeric columns, e.g. spot/cell ID
        df = df.select_dtypes(include=[np.number])

        if gene_names is None:
            gene_names = df.columns.tolist()
            gene_sum = np.zeros(len(gene_names), dtype=np.float64)
            gene_sumsq = np.zeros(len(gene_names), dtype=np.float64)
            print("Number of gene columns:", len(gene_names))

        arr = df.to_numpy(dtype=np.float32)

        gene_sum += arr.sum(axis=0, dtype=np.float64)
        gene_sumsq += np.square(arr, dtype=np.float32).sum(axis=0, dtype=np.float64)
        n_total += arr.shape[0]

        print(
            f"Batch {batch_i}: parquet rows={n_batch}, "
            f"used={arr.shape[0]}, total rows used={n_total}"
        )

        global_start = global_end

    if n_total == 0:
        raise ValueError("No rows were processed. Check row_indices / parquet rows.")

    gene_mean = gene_sum / n_total
    gene_var = gene_sumsq / n_total - gene_mean ** 2

    gene_sum = pd.Series(gene_sum, index=gene_names)
    gene_var = pd.Series(gene_var, index=gene_names)

    return gene_sum, gene_var

# ==============================
# select HEG (top by total UMI)
# ==============================
def select_heg(cnts_df, n_heg):
    gene_sum = cnts_df.sum(axis=0)
    heg = gene_sum.sort_values(ascending=False).head(n_heg).index.tolist()
    return heg, gene_sum


# ==============================
# select HVG (variance)
# ==============================
def select_hvg(cnts_df, n_hvg):
    gene_var = cnts_df.var(axis=0)
    hvg = gene_var.sort_values(ascending=False).head(n_hvg).index.tolist()
    return hvg


# ==============================
# main
# ==============================
def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("pref", type=str)
    parser.add_argument("--n_heg", type=int, default=3000)
    parser.add_argument("--n_hvg", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=100000)
    parser.add_argument("--out", type=str, default=None)
    return parser.parse_args()


def main():
    args = get_args()
    pin_threads()   # after all imports: thread pools of this process = repro_config.sh (logged)
    pref = args.pref

    out_path = args.out if args.out else f"{pref}gene-names.txt"

    # -----------------------------
    # load locs & cnts
    # -----------------------------
    print("Loading locs...")
    locs_df = load_locs(pref)

    locs_df, _, unique_row_indices = remove_duplicate_locs(locs_df, locs_df)

    ensure_parquet_exists(pref, batch_size=args.batch_size)
    
    gene_sum, gene_var = compute_gene_stats_batch(
        pref,
        row_indices=unique_row_indices,
        batch_size=args.batch_size
    )

    # -----------------------------
    # sort HEG / HVG 
    # -----------------------------
    # HEG: total UMI; HVG: variance of the raw counts (population variance, no normalisation), both over
    # the bins of superpixels holding exactly one bin. Descending; ties (also at the cut-offs) by gene name.
    by_value_then_name = lambda s: sorted(s.index, key=lambda g: (-s[g], g))
    heg = by_value_then_name(gene_sum)[:args.n_heg]
    hvg = by_value_then_name(gene_var)[:args.n_hvg]

    print(f"Selected HEG: {len(heg)}")
    print(f"Selected HVG: {len(hvg)}")

    # -----------------------------
    # save HEG / HVG
    # -----------------------------
    base = out_path.replace(".txt", "")
    heg_path = f"{base}-heg.txt"
    hvg_path = f"{base}-hvg.txt"

    write_lines(heg, heg_path)
    write_lines(hvg, hvg_path)

    print(f"Saved HEG to: {heg_path}")
    print(f"Saved HVG to: {hvg_path}")

    # -----------------------------
    # union
    # -----------------------------
    gene_set = list(set(heg).union(set(hvg)))
    print(f"Union size: {len(gene_set)}")

    # -----------------------------
    # sort by total UMI
    # -----------------------------
    # Ties in total UMI break by gene name; iterating the set alone would order them by
    # PYTHONHASHSEED, which changes between runs.
    gene_set_sorted = sorted(gene_set, key=lambda g: (-gene_sum[g], g))

    # -----------------------------
    # save final gene list
    # -----------------------------
    write_lines(gene_set_sorted, out_path)

    print(f"Saved gene list to: {out_path}")


if __name__ == "__main__":
    main()