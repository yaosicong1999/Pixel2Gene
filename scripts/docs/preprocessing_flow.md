# Preprocessing flow: `demo/preprocess.sh` (standard, exp1 logic)

`bash demo/preprocess.sh` (settings in `demo/config.sh`); `bash core/preprocess_pipeline.sh <prefix> [override.sh]` runs it in place (with `ST_TECH` in the override file or the environment) takes one dataset to the point where `impute_filter_train.py` can run.
- Location: every script named here is in `core/` (layout: README).
- Environment: `pixel2gene`.
- Platform type (required): `ST_TECH=sequencing` (Visium HD and other sequencing-based ST) or `ST_TECH=imaging` (Xenium and other imaging-based ST), in the override file or the environment. It sets the QC percentile: 30 for sequencing (keep the top 70% of each QC cluster), 70 for imaging (keep the top 30%). There is no default: the pipeline stops before its first step if `ST_TECH` is unset, unless `QC_UMI_PERCENTILE` is given explicitly. An explicit `QC_UMI_PERCENTILE` overrides the `ST_TECH` value. `ST_TECH`, the percentile and its source (`ST_TECH` or `explicit`) are recorded in the parameters of the `settings` and `qcmask` rows of the log.
- Configuration: the revision's standard preprocessing (exp1 logic). It is not meant to match Fig. 2, whose configuration is `preprocess_pipeline_fig2.sh` (`docs/preprocessing_flow_fig2.md`).
- Settings: every value comes from `repro_config.sh` and is passed explicitly on the step's command line.
- Logging (since 2026-11-25): each step's output in `LOGDIR` (`demo/config.sh`); for `core/preprocess_pipeline.sh`, `<prefix>preprocess_logs/`. Until 2026-11-25 each step appended a row to `<prefix>preprocess_log.tsv` (tag `pre-cleanup-r2`).

Local modules: static import closure. Thread values: as logged on transgene2 (2026-11-17).

```
 INPUTS  <prefix>cnts.parquet  locs.tsv|locs.parquet  radius.txt  he.jpg (0.5 um/px)
         [if raw] he-raw.jpg  pixel-size-raw.txt  locs-raw.*  radius-raw.txt
   |
   |  set -a; source repro_config.sh: OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=96, PYTHONHASHSEED=0, CUBLAS_WORKSPACE_CONFIG=:4096:8
   v
 [decoder]      check_pillow_decoder.py --strict                       out: - (fails unless libjpeg-turbo)
 [settings]     repro_config.py --json                                 out: preprocess_logs/settings.json
 [rescale_*]    [if raw] rescale.py, preprocess.py  (utils.py, image.py)
   |                                                                   out: he.jpg, locs.*, radius.txt
   v
 [tissue_hs]    preprocess_get_mask_hs.py --patch_size 16 --density_thresh 100 --clean_background 1 --min_size 10
   |              --glcm_levels 64 --gmm_seed 45 --gmm_n_init 1                       (HS_*, SEED_HISTOSWEEP_GMM)
   |              local: utils.py, repro_config.py, HistoSweep/{computeMetrics, densityFiltering, textureAnalysis,
   |                     ratioFiltering, generateMask, saveParameters, additionalPlots}.py
   |              threads: OpenBLAS 96, OpenMP 96 (+ scikit-image GNU OpenMP 96, opencv OpenBLAS 1)
   |              out: mask-small-hs.png, HistoSweep_Output/
 [tissue_locs]  preprocess_get_mask_locs.py               superpixels holding exactly one bin (two or more: excluded)
   |              local: utils.py, repro_config.py         threads: OpenBLAS 96          out: mask-small-locs.png
 [tissue]       preprocess_get_mask_combined.py mask-small-hs.png mask-small-locs.png      INTERSECTION (logical AND)
   |              local: utils.py, repro_config.py         threads: OpenBLAS 96          out: mask-small-locs_hs.png
   v
 [features]     extract_features.py --device cuda --smoothen-method cv --seed 0           (SEED_FEATURES; GPU)
   |              HIPT: 192 cls + 384 sub + 3 rgb = 579 per superpixel, 16 shifts; raw and smoothed
   |              local: utils.py, image.py, hipt_4k.py, hipt_model_utils.py, vision_transformer.py,
   |                     vision_transformer4k.py, connected_components.py, reduce_dim.py (not called), repro_config.py
   |              threads: OpenBLAS 96, OpenMP 48, torch 48     out: embeddings-hipt-raw.pickle, embeddings-hipt-smooth.pickle
   v
 [umi]          preprocess_compute_umi.py                 total UMI per bin, bins of single-bin superpixels
   |              local: utils.py, repro_config.py         threads: OpenBLAS 96
   |              out: umi.pickle (per bin), umi_matrix_small.pickle (superpixel matrix, NaN without a bin)
 [genes]        preprocess_select_genes.py --n_heg 3000 --n_hvg 1000                     (N_HEG, N_HVG)
   |              HEG: total UMI; HVG: population variance of the raw counts; both over the single-bin superpixels'
   |              bins (whole capture area); descending, ties by gene name; union sorted by total UMI, ties by name
   |              local: utils.py, repro_config.py         threads: OpenBLAS 96
   |              out: gene-names.txt (training genes), gene-names-heg.txt, gene-names-hvg.txt
 [clusters]     preprocess_cluster_masked_predict.py --embs embeddings-hipt-raw.pickle (QC_FEATURES=raw|smooth)
   |              --mask mask-small-locs_hs.png --method mbkm --n-clusters 30 --random-state 0 --n-init 3 --mbkm-batch-size 1024
   |              MiniBatchKMeans fitted on the tissue mask, labels predicted for every finite superpixel
   |              local: utils.py, visual.py, image.py, repro_config.py
   |              threads: OpenBLAS 96, OpenMP 48, torch 48 (torch is imported)
   |              out: qc_clusters/labels_all.pickle (+ cluster_model.pickle, masks, plots)
 [qcmask]       preprocess_exp1_baseline_umi_filter.py --umi_percentile P --percentile_method linear --plot_umi
   |              P = QC_UMI_PERCENTILE: 30 for ST_TECH=sequencing, 70 for ST_TECH=imaging, or given explicitly
   |              per cluster, tissue superpixels only: threshold = P-th percentile of the cluster's NON-ZERO UMI;
   |              keep UMI > threshold; zero-UMI bins never enter the percentile and are always dropped
   |              local: utils.py, repro_config.py         threads: OpenBLAS 96
   |              out: mask-small-qc.png (training), mask-small-qc_drop.png, qc_per_cluster_counts.csv, qc_umi_cluster_*.png
 [folds]        preprocess_generate_kfold_masks_from_mask.py --block_size 8 --n_folds 10 --fold_method block_yx
   |              GroupKFold over 8 x 8-superpixel blocks of mask-small-qc.png, one group per block (id "row_col",
   |              FOLD_METHOD=block_yx); groups dealt largest first to the lightest fold (no randomness)
   |              local: utils.py, repro_config.py         threads: OpenBLAS 96, OpenMP 96
   |              out: mask-small-qc_{train,test}_fold_{0..9}.png
   v
 READY TO TRAIN  run_train_kfolds.sh <prefix> <out> qc <fold> <epochs> hipt_raw [base seed]
                 -> impute_filter_train.py --seed SEED_TRAINING*100+fold (threads: OpenBLAS 96, OpenMP 48, torch 48)
```

## Notes

**Training genes, HVG ranking.**
- HVG: the population variance (ddof 0) of each gene's raw counts. No normalisation and no log transform.
- HEG: the total UMI.
- Both are computed over the bins of all single-bin superpixels of the capture area, not only the tissue (533,012 bins for CRC-P2).
- Both are ranked in descending order, with ties broken by gene name (also at the N_HEG and N_HVG cut-offs).
- The final list is HEG ∪ HVG, sorted by total UMI, ties by name.
- On CRC-P2 all 1,000 HVG fall inside the 3,000 HEG. The list therefore has 3,000 genes, and N_HVG has no effect there.

**QC filter, exact rule.** For each QC cluster, over the tissue superpixels (`mask-small-locs_hs.png`) with a label:
1. Threshold = `numpy.percentile(UMI[UMI > 0], P, method="linear")`: the P-th percentile of the cluster's non-zero UMI, with linear interpolation. P = 30 for `ST_TECH=sequencing`, 70 for `ST_TECH=imaging`.
2. A bin is kept if and only if its UMI is strictly greater than the threshold. Bins equal to the threshold are dropped.
3. Zero-UMI bins never enter the percentile and are always dropped (1,324 on CRC-P2). A cluster without any non-zero UMI would drop all its bins.

On CRC-P2 (Visium HD, `ST_TECH=sequencing`, P = 30) this keeps 316,559 of 460,224 tissue bins (68.8%; the trial's arm A, the final model). The share is under 70% because ties at the threshold and the zero-UMI bins are dropped. The 30 cluster thresholds range from 3 to 76 UMI. With P = 70 (the imaging setting; the trial's arm B, kept as the QC sensitivity result) it keeps 135,110 bins (29.4%), with thresholds from 13 to 121 UMI.

**Folds.** With P = 30, the folds have 31,655–31,656 test bins and 284,903–284,904 training bins (with P = 70: 13,511 and 121,599). The assignment is not stable when the mask changes: removing a single bin moves about a third of the bins to another fold. Fold masks are therefore only comparable between runs that share the same QC mask.

Seeds, thread counts and parameters are those of `repro_config.sh`. A change there changes the step commands, and with them the `parameters` column of the log.
