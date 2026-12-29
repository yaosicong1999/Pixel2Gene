# uncertainty_quantification/: per-location uncertainty of Pixel2Gene predictions

For each gene, location and scale (8, 16, 32 µm), a p-value for "the gene is detected here" (H0: measured count ≤ 0)
and a Benjamini–Hochberg adjusted p-value (q). Detections at q ≤ 0.1 control the false discovery rate within each
gene × scale × tissue cluster. The test is UTOPIA's cluster-conditional split-conformal test (Jin et al., 2026),
applied to Pixel2Gene's out-of-fold predictions; method and differences from UTOPIA: `../docs/uncertainty_methods.md`.

Only locations retained for training (QC-passed superpixels holding one spot) get p-values: they are the only ones
with a measured count to calibrate against.

## Run

After `demo/predict.sh` (it saves the out-of-fold predictions; see below):

```bash
CONFIG=<DATA>/config.sh python demo/uncertainty.py                           # all predicted genes
CONFIG=<DATA>/config.sh python demo/uncertainty.py --genes my_genes.txt --workers 16
```

On LSF (CPU; CRC-P2-downsampled, 316,559 superpixels × 3,000 genes with `--reference`: 3.5 min with 16 workers, peak 14 GB):

```bash
bsub -q <cpu queue> -n 16 -R "span[hosts=1] rusage[mem=32000]" -o uq.%J.out -e uq.%J.err \
  "CONFIG=<DATA>/config.sh python demo/uncertainty.py --workers 16"
```

| option | default | |
|---|---|---|
| `--genes` | every predicted gene | gene list file |
| `--scales` | `8,16,32` | µm, multiples of 8 |
| `--q` | `0.1` | level for `genes.tsv` detections (maps keep q itself) |
| `--null` | `0` | count threshold c of H0: y ≤ c (per unit, summed counts) |
| `--clusters` | the run's QC clusters | pattern of cluster images per scale with `{s}` (1, 2, 4), e.g. UTOPIA's `he_clusters_image_scale_{s}_num_15.npy` |
| `--ties` | `conservative` | `utopia` reproduces UTOPIA 0.2.0 exactly (ties counted as below; slightly smaller p) |
| `--eval_genes` | none | gene list reported separately in `summary.tsv` |
| `--reference` | none | folder (with `/`) or file prefix of `cnts.parquet` and `locs` of reference counts (benchmark: full depth); adds `V_O`, `P_O` |
| `--oof_dir` | `S/qc_predict_<ENCODER>/qc/oof/` | out-of-fold predictions elsewhere (e.g. `evaluation/gene_reliability.py` output) |
| `--out` | `S/uncertainty_<ENCODER>/` | refuses a folder that holds a finished run |
| `--plots` | none | also one figure per gene (prediction, 8, 16, 32 µm) in `<out>/plots/<gene>.png`: `all`, a gene list file, or `A,B` (about 250 KB per gene) |

## Out-of-fold predictions

Model k is trained on the retained area minus test fold k (90%), and every model predicts the whole grid. The combine
step (`core/combine_kfolds.py`, run by `demo/predict.sh`) averages the 10 maps into the delivered map and then deletes
them. Before that, it saves for each test-fold superpixel the value of the one model that did not train on it, in
`S/qc_predict_<ENCODER>/qc/oof/`: `oof_predictions.npy` (superpixels × genes, float16 as the maps), `oof_index.npz`
(`superpixels` row, col; `fold`) and `oof_genes.txt`. This is about 1/20 of the fold maps (CRC-P2-downsampled, 3,000
genes: about 2 GB). `--no_oof` turns it off.

For a run combined before the combine step saved them, use `--oof_dir` with `evaluation/gene_reliability.py`'s output
(same format), or move `qc/` aside and re-predict.

## Figures

```bash
python uncertainty_quantification/plot.py maps --uq <S>/uncertainty_hipt/ --pred <S>/qc_predict_hipt/qc/ --genes CEACAM5,MKI67 --out maps.png
python uncertainty_quantification/plot.py summary --uq <S>/uncertainty_hipt/ --out summary.png
python uncertainty_quantification/plot.py genes --uq <S>/uncertainty_hipt/ --pred <S>/qc_predict_hipt/qc/ --genes all --workers 16
```

`genes` writes one figure per gene to `<uq>/plots/<gene>.png` (also `demo/uncertainty.py --plots all`).

`maps` needs only the files of the chosen genes (`maps_*um/<gene>.npz`, `qc/cnts-super/<gene>.pickle`) plus
`units_*um.npz`, `clusters.tsv` and `params.json`, so it can run on a laptop.

## Outputs (`S/uncertainty_<ENCODER>/`)

| file | content |
|---|---|
| `maps_<um>um/<gene>.npz` | `p`, `q`: (H/s, W/s) float32 images on the prediction grid (s = 1, 2, 4), NaN where not tested; `score`: q as a confidence score from 0 (q ≥ 0.5) to 1 (q ≤ 0.01) on a log scale, as in UTOPIA (q = 0.1 is 0.41; not a probability); `tested`: 1 tested, 0 not tested (its cluster has fewer calibration units than the minimum), -1 not a retained unit. Detections: `q <= 0.1` |
| `units_<um>um.npz` | each tested unit: `row`, `col` (block), `members` (retained superpixels), `half` (0 = test folds 0–4), `cluster` |
| `genes.tsv` | per gene × scale: units, units in calibrated clusters, detections at `--q`, share |
| `clusters.tsv` | per scale × direction × cluster: calibration and test units, required minimum, calibrated (0 = not tested) |
| `families.csv.gz` | per gene × scale × direction × cluster × α (0.05, 0.1, 0.2): calls `R`, `V_D` (calls whose held-out count ≤ c), `P_D` (test units with count > c); with `--reference` also `V_O`, `P_O` |
| `summary.tsv` | per gene set × scale × α: share of calibrated families with calls, within-cluster FDR (mean FDP over calibrated families, 0 without calls), FDP given calls, call-weighted FDP, calls, power; `_ref` columns against `--reference` |
| `params.json` | inputs and settings; `share_units_tested` per scale |

The within-cluster FDR in `summary.tsv` is evaluated against the held-out measured counts of the test half: the
quantity the method controls. It needs no extra data.

## Files

| file | |
|---|---|
| `conformal.py` | p-values (`ties`), BH, minimum calibration rule, per-cluster test |
| `data.py` | retained superpixels and folds, OOF predictions, counts, clusters, units per scale |
| `run.py` | the run and its outputs (`python uncertainty_quantification/run.py --help` for direct use) |
| `plot.py` | figures: `maps` (prediction and detections per scale for chosen genes; not-tested units in dark grey), `genes` (the same, one file per gene) and `summary` (FDR and power against alpha) |
| `../demo/uncertainty.py` | entry point: reads `CONFIG` |
