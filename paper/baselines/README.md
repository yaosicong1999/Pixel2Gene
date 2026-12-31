# baselines/: evaluation baselines of one dataset

`run_baselines.sh` computes the baselines of the main table from the downsampled counts, on one node (CPU), with
the same `CONFIG` as `demo/` and a folder `PREP` where `demo/preprocess.sh` has finished. One folder per method and
setting under `OUT_ROOT` (default: the parent folder of `S`), each with `cnts-super/<gene>.pickle` (the per-gene
format of Pixel2Gene's combined predictions), `predict-gene-names.txt` and `params.txt`; a setting whose folder
exists is skipped. Defaults (all can be set in the environment): `METHODS="gaussian spatialknn histknn constant"`,
`GAUSSIAN_SIGMAS="1 2 4"` (superpixels: 8, 16, 32 µm), `SPATIALKNN_K="9 25 49"`, `HISTKNN_K="10 50 100"`
(z-scored HIPT; references = every single-bin superpixel of the domain, the query itself included; no folds),
`MASK=PREP/mask-small-locs.png` (domain, input support and output: single-bin superpixels; no tissue mask), genes: as for `demo/predict.sh` (`PRED_GENES_FILE`, `N_PRED_HEG`, `N_PRED_HVG`, `MAX_PRED_GENES`; default every
training gene of `PREP/gene-names.txt`, at most 3,000), written to `OUT_ROOT/baselines_genes/genes-to-predict.txt`.
`common.py`, `spatial.py` and `histology_knn.py` are copies of `benchmarks/crcp2d_downsampling/baselines/`
code (tag `r2-crcp2d-benchmark`) with the same computation; only paths, output folders and the device (CPU) differ, and histology kNN uses every
observed bin as reference instead of each fold's training bins.

```bash
CONFIG=<config> PREP=<preprocessed folder> bash paper/baselines/run_baselines.sh
METHODS=gaussian bash paper/baselines/run_baselines.sh
bsub -q mingyao_normal -n 8 -R "span[hosts=1] rusage[mem=100000]" -o baselines.%J.out -e baselines.%J.err \
    "CONFIG=<config> PREP=<preprocessed folder> bash paper/baselines/run_baselines.sh"
```

Memory: histology kNN dominates. On CRC-P2-downsampled (about 665,000 tissue superpixels) it used 28 GB with 544
genes and 8 k values (measured, frozen benchmark); with the 3,000 training genes and 3 k values expect about 65 GB
(3 k × superpixels × genes × 8 bytes, plus counts and features), hence 100000 MB above. The other methods need
much less.

## Sprod

`METHODS=sprod` (not in the default list) runs Sprod as in the benchmark: `sprod_run.py` is a copy of the frozen
`benchmarks/crcp2d_downsampling/sprod/sprod_full_run.py` of the tag `r2-crcp2d-benchmark` (input preparation, conversion), Sprod itself runs unmodified
(`sprod.py <input> <output> -y batch`, every other argument default, numpy seed 0, one BLAS thread, 16 workers) from
`SPROD_REPO` in the env `SPROD_ENV`. Output: `OUT_ROOT/run_sprod/`; Sprod's own files in `SPROD_WORK`
(default `OUT_ROOT/sprod_work/`).

- `SPROD_GENES_FILE`: gene names Sprod runs on (default: the predicted genes).
- `SPROD_EXISTING`: folders of existing Sprod maps for the same input and mask. Genes found there are linked into
  `run_sprod/cnts-super/` and left out of the run (a gene's Sprod output does not depend on the other input genes).
- `SPROD_FEATURES_DIR`: folder with `spot_level_intensity_features.csv` and `spot_level_texture_features.csv` of an
  earlier Sprod run on the same image and spots; linked into the input folder, so Sprod skips its feature extraction.

Cost on CRC-P2-downsampled (545,511 bins; measured with 544 genes): feature extraction 8.2 h, denoising 20 h on 16
workers, about 200 GB. Neither depends much on the number of genes. Use 17 slots on one host.
