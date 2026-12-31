# Preprocessing flow, Fig. 2 configuration: `preprocess_pipeline_fig2.sh`

Kept for the record (2026-11-17). The standard preprocessing is `preprocess_pipeline.sh` (`docs/preprocessing_flow.md`). This file describes the former `preprocess_pipeline.sh`, now `preprocess_pipeline_fig2.sh` (the `dist_superpixel` flow).

`bash figures/archive/main_figs/fig2/preprocess_pipeline_fig2.sh <prefix>` takes one Visium HD dataset to the point where `impute_filter_train.py` can run. It uses the configuration of the paper's Fig. 2.
- Location: `preprocess_pipeline_fig2.sh`, `dist_superpixel.py`, `select_genes_heg.py`, `cluster_hist.py`, `cluster_basic.py` and
  `plot_labels_overlay.py` are in `figures/archive/main_figs/fig2/`, `my_utils.py` in `shared/`, everything else in `core/` (layout: README). The
  pipeline runs from `core/`.
- Environment: `pixel2gene`.
- Settings: thread counts and seeds come from `repro_config.sh`.
- Logging: every step appends a row to `<prefix>preprocess_log.tsv` with its parameters, the md5s of the script and of `repro_config.sh`, the output md5s, and the step's pinned thread pools. The step's stdout and stderr go to `<prefix>preprocess_logs/<step>.log`.

How this was traced (2026-11-16, transgene2):
- Static: `python` lines of the driver plus the AST import closure.
- Dynamic: `bash -x`, plus a `sitecustomize.py` recording argv and the local modules loaded by each Python process.
- Result: the dynamic run executed 8 Python processes, and their local modules equal the static closure. The tracer changed no output md5 (89 of 89 identical).
- `rescale.py` and `preprocess.py` (marked `[if raw]`) run only when raw-resolution inputs are given, so they were not exercised.

```
 INPUTS  <prefix>cnts.parquet  locs.tsv|locs.parquet  radius.txt  he.jpg (0.5 um/px)
         [if raw] he-raw.jpg  pixel-size-raw.txt  locs-raw.*  radius-raw.txt
   |
   |  preprocess_pipeline.sh: set -a; source repro_config.sh
   |    OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=96 (P2G_THREADS), PYTHONHASHSEED=0, CUBLAS_WORKSPACE_CONFIG=:4096:8
   v
 [decoder]   check_pillow_decoder.py --strict
   |           local: -                                        out: - (fails unless Pillow decodes with libjpeg-turbo)
   v
 [settings]  repro_config.py --json
   |           local: -                                        out: preprocess_logs/settings.json
   v
 [rescale_image, pad_image]  [if raw]  rescale.py --image -> preprocess.py --image
   |           local: utils.py, image.py                       out: he-scaled.jpg, he.jpg
 [rescale_locs, rescale_radius]  [if raw]  rescale.py --locs | --radius
   |           local: utils.py                                 out: locs.*, radius.txt
   v
 [tissue]    preprocess_get_mask_hs.py --patch_size 16 --density_thresh 100 --clean_background 1
   |             --min_size 10 --glcm_levels 64 --gmm_seed 45 (SEED_HISTOSWEEP_GMM) --gmm_n_init 1
   |           local: utils.py, repro_config.py, HistoSweep/{computeMetrics, densityFiltering,
   |                  textureAnalysis (GaussianMixture(4)), ratioFiltering, generateMask,
   |                  saveParameters, additionalPlots}.py
   |           threads: OpenBLAS 96, OpenMP 96 (+ scikit-image GNU OpenMP 96, opencv OpenBLAS 1)
   |           out: mask-small-hs.png, HistoSweep_Output/
   v
 [features]  extract_features.py --device cuda --smoothen-method cv --seed 0 (SEED_FEATURES)
   |           HIPT (weights/hipt/): 192 cls + 384 sub + 3 rgb = 579 per 16-px superpixel, 16 shifts, cv smoothing
   |           local: utils.py, image.py, hipt_4k.py, hipt_model_utils.py, vision_transformer.py,
   |                  vision_transformer4k.py, connected_components.py, reduce_dim.py (not called), repro_config.py
   |           threads: OpenBLAS 96, OpenMP 48, torch 48 (GPU step)
   |           out: embeddings-hipt-raw.pickle, embeddings-hipt-smooth.pickle
   v
 [umi]       dist_superpixel.py --umi_only
   |           local: utils.py, repro_config.py
   |           threads: OpenBLAS 96, OpenMP 96
   |           out: umi.pickle   (per-bin total UMI of the unique tissue bins)
   v
 [genes]     select_genes_heg.py --min_umi 20 --tie_break name
   |           local: utils.py, repro_config.py
   |           threads: OpenBLAS 96
   |           out: gene-names.txt (14,242 genes: total UMI > 20, by total UMI, ties by name), count_df.tsv
   v
 [clusters]  cluster_hist.py --embeddings embeddings-hipt-smooth.pickle --mask mask-small-hs.png
   |             --method km --n_clusters 15 --random_state 0 (SEED_QC_KMEANS) --n_init 10 (N_INIT_QC_KMEANS)
   |           local: cluster_basic.py, utils.py, image.py, visual.py, connected_components.py,
   |                  reduce_dim.py (no PCA), plot_labels_overlay.py, my_utils.py, repro_config.py
   |           threads: OpenBLAS 96, OpenMP 48, torch 48 (torch is imported, so OpenMP is 48)
   |           out: clusters_hipt/nclusters015/labels.pickle (+ label plots, masks/)
   v
 [trainmask] dist_superpixel.py --n_clusters 15 --umi_percentile 30 --block_size 8 --n_folds 10 --fold_groups paper2025
   |           per cluster: drop bins with UMI 0 or <= the 30th percentile of the cluster's non-zero UMI;
   |           GroupKFold(10) over 8 x 8-superpixel blocks, paper block ids (no randomness)
   |           local: utils.py, repro_config.py
   |           threads: OpenBLAS 96, OpenMP 96
   |           out: mask-small-filter_he_qc.png, mask-small-pred_he_qc.png, hipt_cl/,
   |                mask-small-filter_he_qc_{train,test}_fold_{0..9}.png
   v
 READY TO TRAIN  run_train_kfolds.sh <prefix> <out> filter_he_qc <fold> <epochs> hipt_raw [base seed]
                 -> impute_filter_train.py --seed SEED_TRAINING*100+fold (threads: OpenBLAS 96, OpenMP 48, torch 48)
```

Every local module above is loaded from the scripts folder. `preprocess_get_mask_hs.py` appends `HistoSweep/` to `sys.path`, but the top-level `utils.py` still takes precedence. As a result, HistoSweep's own `image.py`, `preprocess.py`, `rescale.py` and `utils.py` are never loaded.

Seeds and thread values are those of `repro_config.sh` at the time of tracing. A change there changes the commands, and therefore the `parameters` column of the log.

## Fold ids: the `paper2025` stride quirk

The fold masks of this flow come from `dist_superpixel.py --fold_groups paper2025`. This is the only place where the `paper2025` ids are used; the standard pipeline uses `"row_col"` block ids.

**How the ids are computed.** Each 8 × 8-superpixel block gets the integer id `(y // 8) * (H // 8) + (x // 8)`, with H = the number of mask rows. This uses the row count as the stride, where the number of block columns is what would make the ids unique.

**Effect on CRC-P2.**
- The image has 98 block rows (H // 8 = 98) and 106 block columns.
- So a block in block-columns 98–105 gets the same id as the block one row down and 98 columns to the left, and GroupKFold treats the pair as one group, which always lands in one fold.
- Merged pairs:
  - on the paper's training mask (316,603 bins, 8,324 blocks): 395 pairs, giving 7,929 groups;
  - on the exp1 p70 / standard QC mask (135,110 bins, 8,039 blocks): 358 pairs, giving 7,681 groups.

**What it affects.** Only the grouping changes. Balance is unaffected: all 10 test folds hold the same number of bins (± 1). The quirk is kept because these ids are what reproduce the paper's 20 fold masks.

