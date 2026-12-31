# 5. Evaluation

Compares every method with the original counts in `inputs_original/`, which no method has seen. CPU only:

```bash
B=$D/baselines
RUNS="$D/in_sample/qc_predict_hipt/qc $B/run_gaussian_8um $B/run_gaussian_16um $B/run_gaussian_32um \
      $B/run_spatialknn_k9 $B/run_spatialknn_k25 $B/run_spatialknn_k49 \
      $B/run_histknn_k10 $B/run_histknn_k50 $B/run_histknn_k100 $B/run_constant downsampled" \
NAMES="Pixel2Gene gaussian_8um gaussian_16um gaussian_32um spatialknn_k9 spatialknn_k25 spatialknn_k49 \
       histknn_k10 histknn_k50 histknn_k100 constant downsampled" \
PREP=$D/preprocess TRUTH_DIR=$D/inputs_original OUT=$D/evaluation NMI=1 bash paper/evaluation/run_evaluation.sh
```

`RUNS` are the folders to score and `NAMES` their labels, in the same order. `downsampled` is the input itself. Leave out what
you did not run. After part 3, add `$D/in_sample/qc_predict_uni/qc` and `$D/in_sample/qc_predict_virchow2/qc` with a label each.

The genes are the union of the top 300 by total count and the top 300 by variance of the **input** (`N_EVAL_HEG`, `N_EVAL_HVG`),
so the truth plays no part in choosing them.

## Results in `$D/evaluation/`

| file | content |
|---|---|
| `summary.tsv` | one row per method: medians over the genes, and NMI |
| `paired.tsv` | each method against Pixel2Gene (the first run): share of genes where it is better, Wilcoxon p |
| `per_gene_<name>.tsv` | every score of every gene |
| `eval-gene-names.txt` | the genes |

```bash
column -t -s $'\t' $D/evaluation/summary.tsv | less -S
```

- `Pearson`, `Spearman`, `Cosine`: higher is better. `RMSE`, `MAE`: lower is better, computed after dividing each gene by its sum.
- `_truthpos`: only locations where the original count is above 0. `_all`: every location.
- The constant map has no correlation (empty cells), because it does not vary.
- `NMI_mean`: agreement of the clusters (k = 15) with those of the original counts, over 5 seeds. Without `NMI=1` this column
  is left out and the run is shorter.
- `MoranI_8um`: spatial smoothness. It describes the maps and is not a measure of accuracy.

A method whose `per_gene_<name>.tsv` exists is not scored again, so you can add methods later with the same command and a longer
list. After changing the genes, the truth or the mask, use a new `OUT`.

More options, and evaluation without a truth: `../paper/evaluation/README.md`. Per-location uncertainty of the predictions:
`../uncertainty_quantification/README.md`.
