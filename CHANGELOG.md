# Changelog

## v2.1: new folder layout

- `scripts/` is gone: the pipeline (`core/`, `demo/`, `uncertainty_quantification/`, `env/`, `weights/`, `tools/`, `docs/`,
  `run_pixel2gene.sh`) is at the top of the repository, the analyses of the manuscript are in `paper/`. The entries below
  use the old paths. `format_visiumHD/` and `format_xenium/` are now `data_formatting/{visium_hd,xenium}/`; the example
  data are in `demo/example/CRC-P2/`, with a config.
- Fixed: `cross_sample_baselines.py` could not find its modules; the `data_formatting/` scripts take the data folder as an
  argument; the jobs in `paper/post_xenium_visium_hd/` run from the repository (`P2G_REPO`).
- Fixed: `tools/collect_run_metrics.py` added up the times of a step that was run more than once into the same log. It now
  gives the mean per run (column `n_runs`).
- Release v2.1 has HIPT-based fold models (final configuration) and the HIPT encoder weights attached (README.md, Trained
  models; `weights/README.md`).
- New `tutorial/`: training, loading the released models, UNI / Virchow2, baselines and evaluation on CRC-P2-D.
- Fixed: `paper/evaluation/run_evaluation.sh` looked for `core/` in the wrong folder after the move.
- Removed: `config/run.example.sh` (options that no longer exist), `docs/moved_files.tsv`, `docs/preprocessing_flow_fig2.md`.

## 2026-12-22: `main_figs/` archived, figure scripts go to `figures/`

- `main_figs/` moved to `figures/archive/main_figs/`: it reproduces the revision 1 Fig. 2 and Supp. Fig. 2a from the
  paper's checkpoints and is kept for reference. Only the relative paths in `reproduce_fig2.sh`,
  `preprocess_pipeline_fig2.sh` and `fig2_a_evidence.sh` changed. `docs/moved_files.tsv` and the entries below keep the
  old paths.
- The scripts of the revision 2 figures live in `figures/`, one subfolder per figure.

## 2026-12-19: `QC_MASK=random_matched`, the control arm of the quality-filtering ablation

- New config setting `QC_MASK` (default `umi`, unchanged behaviour). With `QC_MASK=random_matched`,
  `demo/preprocess.sh` keeps the UMI QC mask as `mask-small-qc_umi.png` and replaces `mask-small-qc.png` with
  `core/preprocess_random_matched_mask.py`: per QC cluster, as many superpixels as the UMI mask keeps, drawn at random
  (seed `QC_MASK_SEED`, default 0) from the tissue mask `mask-small-locs_hs.png`. Folds, training and prediction then
  run on it unchanged. A summary per cluster is written next to the mask (`mask-small-qc.png.summary.csv`).
- Port of revision 1's `preprocess_exp2_contour_only_matched.py` (exp2, removed in 2d0516f), which took the per-cluster
  counts from a CSV; here they are counted from the UMI mask. Used for the Xenium stripe and CosMx FOV ablations
. Tested on a synthetic mask: per-cluster sizes match exactly.

## 2026-12-14: conda env renamed to `pixel2gene`

- The locked environment `pixel2gene_r2_openblas` is now called `pixel2gene`: the default `CONDA_ENV` of
  `demo/config.sh`, `core/preprocess_pipeline.sh` and `config/run.example.sh`, the default `ENV_NAME` of
  `env/install_pixel2gene.sh`, and the lock files `env/environment.pixel2gene.explicit.txt`
  and `env/requirements.pixel2gene.lock.txt` (renamed; package lists unchanged). The record-only export
  `env/environment.pixel2gene.lock.yml` (it could not be solved) is removed; the explicit lock holds the same packages.
  Only the name changed: same packages, same BLAS, same thread settings. Records written before this date
  (`docs/moved_files.tsv`, the acceptance-test entry below) keep the old name.
- Install by platform (README.md): Linux and WSL2 keep the exact lock; new `env/environment.macos-arm64.yml` (Apple
  silicon) and `env/environment.windows.yml` (native Windows, CUDA 12.4 PyTorch) pin the lock's versions, solved from
  conda-forge with OpenBLAS, PyTorch and Pillow from PyPI. Every route creates the env `pixel2gene`. Not
  bit-reproducible; both solves checked with micromamba for their platform.
- Existing dataset configs that set `CONDA_ENV=pixel2gene_r2_openblas` keep working as long as an env of that name
  exists; rename the env (`conda rename -n pixel2gene_r2_openblas pixel2gene`) and those configs together.
- `demo/train.sh` and `demo/predict.sh` run `core/check_env.py` after activating `CONDA_ENV` and stop if it fails,
  so that an older env of the same name cannot run silently (as on the cluster, 2026-12-14).

## 2026-12-14: all model weights in `weights/`

- HIPT, UNI and Virchow2 weights are read from one folder, `scripts/weights/` (not in git; `weights/README.md`), or the
  folder in the environment variable `P2G_WEIGHTS`:
  `weights/hipt/` (was `core/vit_checkpoints/`), `weights/uni/pytorch_model.bin` (was the hard-coded
  `/home/<user>/assets/ckpts/vit_large_patch16_224.dinov2.uni_mass100k/`), and `weights/virchow2/{config.json,model.safetensors}`
  (was the Hugging Face cache `~/.cache/huggingface/hub/`; timm now builds the model from these two files, same model and
  weights). `--ckpt_dir` still overrides UNI's folder.
- The paths are defined once, in `core/features/registry.py` (`WEIGHTS_DIR`); `features/hipt_extract.py`,
  `features/hipt.py` and `features/vit_tile.py` read them from there. Only the weight paths changed, the weights and
  the features do not (the sidecar .json records each checkpoint's md5). These `core/` files' md5s no longer match
  earlier run logs (previous versions: git history).
- `config/run.example.sh`: the unused `UNI_CKPT` line is removed.

## 2026-12-13: out-of-fold predictions saved at combine; per-location uncertainty

- `core/combine_kfolds.py` saves the out-of-fold predictions by default, before it removes the fold maps:
  `<mask_pref>/oof/` (`oof_predictions.npy`, `oof_index.npz`, `oof_genes.txt`; the format of
  `evaluation/gene_reliability.py`). For each test-fold superpixel it keeps the value of the model whose test fold holds
  it. It needs the test-fold masks and every fold map, and stops before combining or removing anything if one is
  missing. `--no_oof` restores the previous behaviour. The combined maps are unchanged.
  This is the first change to a `core/` file since the 2026-11-25 cleanup: its md5 no longer matches earlier run logs
  (the previous version: git history).
- New `uncertainty_quantification/` and `demo/uncertainty.py` (step 4 in `demo/README.md`): cluster-conditional
  split-conformal p-values with Benjamini–Hochberg control at the retained locations, after UTOPIA 0.2.0; method in
  `docs/uncertainty_methods.md`. `demo/submit_lsf.sh` submits it when `STEPS` lists `uncertainty`
  (`LSF_MEM_UNCERTAINTY` in `demo/config.sh`).

## 2026-11-27: benchmark folder removed

- `benchmarks/crcp2d_downsampling/` (the frozen CRC-P2-downsampled benchmark) is removed; tag `r2-crcp2d-benchmark`
  holds it. Its data folder no longer exists, so it was not rerunnable. `baselines/` and `evaluation/` replace it.

## 2026-11-25: run scripts

- `demo/config.sh` (one dataset's settings) and the step scripts `demo/preprocess.sh`, `demo/train.sh`,
  `demo/predict.sh` (run on one GPU node); `demo/submit_lsf.sh` submits them as chained LSF jobs.
- `run_pixel2gene.sh` runs the three step scripts in order, or `--lsf` to submit them.
- `core/preprocess_pipeline.sh` is a thin wrapper that runs `demo/preprocess.sh` in place on a prefix; its
  stand-alone version (arm A: commit 56c40af) is in the frozen tags `r2-crcp2d-benchmark` and `pre-cleanup-r2`.

## 2026-11-25: cleanup of revision-1 code

### Removed
- 202 files outside the dependency closure were removed. The closure covers:
  - the pipeline: run template, preprocessing, features, training, prediction, combine, reliability outputs and
    environment checks;
  - the Fig. 2 package;
  - `benchmarks/crcp2d_downsampling/`;
  - the downsampling analyses.
- Tag `pre-cleanup-r2` (b6bb10e) holds every removed file at its old path.
- `docs/removed_files.tsv` lists each removed file with its md5, revision-1 status, reason and `public_repo_required`.
  Files marked yes must come back, checked, before the public repository is updated.
- Among the removed files:
  - the outdated run scripts (`demo_*`, `revision_demo_*`, `revision_run_stripe_*`, `run_preprocessing*.sh`);
  - `legacy/`, whose revision-1 extractors are identical to revision 1's `uni.py` and `virchow2.py`;
  - the unused parts of the vendored HistoSweep (see `core/HistoSweep/README.md`).
- Kept, although revision-1 code: the negative-binomial option and four CRC-P2-D clustering and ICC scripts. README marks
  them "not yet re-checked".

### Layout
- The remaining files moved into purpose folders: `core/`, `main_figs/fig2/`, `shared/`, `simulation/` and `env/`
  (README, Layout). Every moved file kept its name and content (`git mv`, its own commit). `docs/moved_files.tsv` maps old
  to new paths with md5s, for the tags and for the paths in as-run records.
- `core/` is flat, so its scripts still import from their own folder, and none of its files changed. The md5s in
  earlier run logs still identify them.
- Scripts outside `core/` find modules of `core/` and `shared/` through `config/pythonpath.sh`, which their launchers
  source; the benchmark's `config/paths.py` adds the same two folders. No import statement changed.
- The HIPT weights live in `core/vit_checkpoints/` (not in git).
- Path updates:
  - `main_figs/fig2/reproduce_fig2.sh`, `preprocess_pipeline_fig2.sh` and `fig2_a_evidence.sh`.
    `preprocess_pipeline_fig2.sh` now runs from `core/`: the old HIPT command line loads `vit_checkpoints/` from the
    working folder.
  - `env/install_pixel2gene.sh`.
  - Benchmark: `config/paths.py`, `evaluation/score_per_gene.py`, `jobs/common.sh`, `jobs/trial/*.sh` and
    `encoders/extract_job.sh`.

## 2026-11-21: one feature-extraction entry point; emb_type renames

### Feature extraction
- `extract_features.py --encoder {hipt,uni,virchow2} --prefix DIR/ [--out DIR/]` is the single entry point. It writes
  `embeddings-<encoder>.pickle` and a `.json` sidecar (method, layout of the dims, model ID and weights md5,
  precision, forward passes, timings, GPU, peak memory, md5s).
- Encoders are defined in `features/registry.py`. Adding another ViT foundation model is one registry entry.
- **HIPT** is unchanged:
  - `features/hipt_extract.py` is the former `extract_features.py`, byte-identical (md5 243f3217, the version in arm A's
    preprocessing log).
  - The old command line `extract_features.py PREFIX ...` still writes `embeddings-hipt-raw.pickle` and
    `embeddings-hipt-smooth.pickle`, as the preprocessing pipeline expects.
- **UNI / Virchow2:** `features/vit_tile.py` and `features/tiling.py`, moved unchanged from `extract_features_tile.py`,
  which stays as a thin wrapper with its old command line.
- **Acceptance test** on CRC-P2-downsampled, with all three encoders in env `pixel2gene_r2_openblas`: the outputs are
  byte-identical to arm A's HIPT features (md5 3ca00b53) and to the 2026-11-20 UNI (c352aaa9) and Virchow2 (cc3ed269)
  tile features.
- **Legacy extractors:** `uni.py` and `virchow2.py` moved, unchanged, to `legacy/` (see `legacy/README.md`). They
  produced only the revision-1 encoder comparison and its cost benchmarks. They are no longer in the training
  command line's choices.

### emb_type (impute_by_basic.get_embeddings, impute_filter_train.py --emb_type)

| emb_type | before 2026-11-21 | now |
|---|---|---|
| `hipt` | `embeddings-hipt-smooth.pickle` (HIPT smoothed by the pipeline) | `embeddings-hipt.pickle`: raw HIPT, `extract_features.py --encoder hipt` |
| `uni` | `embeddings-uni-raw.pickle` (`legacy/uni.py`, revision 1) | `embeddings-uni.pickle`: tiled UNI, `--encoder uni` |
| `virchow2` | `embeddings-virchow2-smooth.pickle` (`legacy/virchow2.py`, revision 1) | `embeddings-virchow2.pickle`: tiled Virchow2, `--encoder virchow2` |
| `hipt_raw` | `embeddings-hipt-raw.pickle` | alias of `hipt`: `embeddings-hipt.pickle`, else `embeddings-hipt-raw.pickle` |
| `uni_tile`, `virchow2_tile` | `embeddings-{uni,virchow2}-tile.pickle` | aliases of `uni`, `virchow2`: the unified name, else the tile name |
| `hipt_smooth` (new) | | `embeddings-hipt-smooth.pickle` (the old meaning of `hipt`) |
| `uni_legacy`, `virchow2_legacy` (new, loader only) | | the old meanings of `uni` and `virchow2` |
| `uni_pca`, `uni_pca_gene_pca` | unchanged | unchanged |

- **No silent change of meaning:** if `hipt`, `uni` or `virchow2` is requested and only the file of its old meaning
  exists, the loader raises an error that names the type to use instead.
- **Default:** the training default `--emb_type` is now `hipt` (was `uni`).
- **Old scripts:** revision-1 scripts that pass `emb_type='hipt'` (smoothed), `'uni'` or `'virchow2'` in the old
  meaning need `hipt_smooth`, `uni_legacy` or `virchow2_legacy` to re-run. Those are `revision_demo_train_exp1.sh`,
  `demo_predict_xenium_gastric.sh`, `revision_demo_train_{uni,virchow2}.sh`, `revision_demo_predict_{uni,virchow2}.sh`,
  `run_commands.sh` and `job_virchow2_f32_preprocess.sh`.
- **Not changed:** frozen and running trials that use `hipt_raw`, `uni_tile` or `virchow2_tile`.
