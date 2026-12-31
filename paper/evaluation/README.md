# evaluation/: scoring predictions, with or without a truth

`run_evaluation.sh` scores prediction folders (Pixel2Gene work folders, `baselines/` run folders, or `downsampled`,
the config's `INPUT` counts) on one node (CPU).
- **Genes:** `EVAL_GENES_FILE`; else the training-gene rule on the input counts with `N_EVAL_HEG` / `N_EVAL_HVG`
  (top by total UMI ∪ top by variance, `core/preprocess_select_genes.py`); else every predicted gene. Then only the
  genes predicted by every run. The truth is never used to choose genes. The list used is `OUT/eval-gene-names.txt`.
- **Domain:** superpixels of `PREP`'s tissue mask holding exactly one input bin; with a truth, only those where the
  truth is defined too (one domain for every metric).
- **Always:** Moran's I at 8 µm per gene and run (descriptive).
- **With `TRUTH_DIR`** (the full-depth `cnts.parquet` and locs): Pearson, Spearman and cosine (truth > 0, and all
  bins), RMSE and MAE (each gene's vector divided by its sum), the paired comparisons against `REFERENCE` (share of
  genes better, two-sided Wilcoxon p), and with `NMI=1` the Fig. 2c clustering (k = 15) NMI over 5 seeds. These are
  computed as in the `benchmarks/crcp2d_downsampling/evaluation/` code of the tag `r2-crcp2d-benchmark`.
- **Outputs in `OUT`:** `eval-gene-names.txt`, `per_gene_<name>.tsv`, `summary.tsv` (medians); with a truth also
  `per_gene_original.tsv`, `paired.tsv`, `nmi/`. A run whose per-gene file exists is skipped; use a new `OUT` after
  changing the genes, the truth or the mask.

```bash
CONFIG=<config> PREP=<preprocessed folder> RUNS="<folder> ... downsampled" bash paper/evaluation/run_evaluation.sh
CONFIG=<config> PREP=<preprocessed folder> RUNS="..." TRUTH_DIR=<full-depth folder> N_EVAL_HEG=300 N_EVAL_HVG=300 NMI=1 bash paper/evaluation/run_evaluation.sh
bsub -q mingyao_normal -n 8 -R "span[hosts=1] rusage[mem=32000]" -o evaluation.%J.out -e evaluation.%J.err \
    "CONFIG=<config> PREP=<preprocessed folder> RUNS='<folder> ... downsampled' TRUTH_DIR=<full-depth folder> bash paper/evaluation/run_evaluation.sh"
```

Settings from the environment: `RUNS`, `NAMES`, `TRUTH_DIR`, `PREP`, `EVAL_GENES_FILE`, `N_EVAL_HEG`, `N_EVAL_HVG`,
`REFERENCE`, `NMI` (0 or 1), `OUT`, `WORKERS` (default 8). Memory: the frozen per-gene scoring peaked at about 16 GB,
the NMI clustering at 4-7 GB.
