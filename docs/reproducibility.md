# Environment, reproducibility and encoders

## Environment and reproducibility

The revision analyses run in the conda env `pixel2gene` (linux-64, Python 3.8.19, PyTorch 2.4.1, CUDA 12.4): reproducible on one machine with this environment; BLAS = OpenBLAS 0.3.20, threads = 96 (OpenMP 48 in steps that import PyTorch). The same machine, this environment and `core/repro_config.sh` give identical outputs. Variability across BLAS libraries, thread counts or hosts is not covered.

Preprocessing: `demo/preprocess.sh` is the standard pipeline (`docs/preprocessing_flow.md`); `core/preprocess_pipeline.sh` runs it in place on a prefix.

### Install

**Primary route: the explicit lock.** It installs the exact packages, without solving:

```bash
conda create -n pixel2gene --file env/environment.pixel2gene.explicit.txt
conda activate pixel2gene
pip install --no-deps -r env/requirements.pixel2gene.lock.txt
conda env config vars set OMP_NUM_THREADS=96 OPENBLAS_NUM_THREADS=96 MKL_NUM_THREADS=96 NUMEXPR_NUM_THREADS=96
conda deactivate && conda activate pixel2gene && python core/check_env.py
```

**Installer.** `bash env/install_pixel2gene.sh` (env name: `ENV_NAME`, default `pixel2gene`) runs the same lock commands, then `check_env.py`, then verifies that the installed package list equals the lock. It never modifies an existing env and never changes global conda settings.

There is no solve-based route. A test of one (2026-11-17) let conda replace the pinned PyTorch 2.4.1 CUDA build with 1.7.0 CPU.

**Do not `conda install` anything into the env.** A solve can switch numpy, scipy and scikit-learn back to MKL: PyTorch declares `blas * mkl`. To change the env, edit the lock and re-create the env from it.

`python core/check_env.py` checks the contract in the active env:
- numpy, scipy and scikit-learn use OpenBLAS 0.3.20;
- the four thread variables equal `P2G_THREADS`;
- `check_pillow_decoder.py --strict` passes.

### Install by platform

Every route creates a conda env named `pixel2gene` (the default `CONDA_ENV` of `demo/config.sh`).

| platform | how | reproducible? | GPU steps (preprocessing, training) |
|---|---|---|---|
| **Linux** (x86_64), also **Windows via WSL2** | the lock: `bash env/install_pixel2gene.sh` (above) | yes, bit-identical on the reference machine | NVIDIA, CUDA 12.4 |
| **macOS** (Apple silicon) | `conda env create -f env/environment.macos-arm64.yml` | no: same versions, solved | none (no CUDA): evaluation, baselines and uncertainty only |
| **Windows** (native) | `conda env create -f env/environment.windows.yml` | no: same versions, solved | NVIDIA, CUDA 12.4 (PyTorch index) |

The two solved environments pin the lock's versions (Python 3.8, numpy 1.23.5, scikit-learn 1.3.2, PyTorch 2.4.1, ...)
with OpenBLAS from conda-forge, and take PyTorch and Pillow from PyPI (the PyPI Pillow wheel keeps the
libjpeg-turbo decoder of the reference embeddings). Builds and BLAS versions still differ from the lock, so outputs
are not guaranteed to be identical; the clustering-based steps are the most sensitive. `core/check_env.py` reports the
differences. Both solves were checked with micromamba for their platform (2026-12-14).

- **macOS with an Intel conda on Apple silicon** (it runs under Rosetta and reports macOS 10.16, so the solve fails):
  `CONDA_SUBDIR=osx-arm64 CONDA_OVERRIDE_OSX=$(sw_vers -productVersion) conda env create -f env/environment.macos-arm64.yml`,
  then `conda activate pixel2gene && conda config --env --set subdir osx-arm64`. An arm64 Miniforge avoids this.
- **Windows:** the driver scripts (`run_pixel2gene.sh`, `demo/*.sh`, `paper/`) are bash; run them
  from Git Bash, or use WSL2 with the lock.
- On macOS's default shell (zsh), `#` starts a comment only after `setopt interactivecomments`.

### Files

| File | Role |
|---|---|
| `env/environment.pixel2gene.explicit.txt` | `conda list --explicit` with URLs and md5s: the lock to install from |
| `env/requirements.pixel2gene.lock.txt` | pip packages (installed with `--no-deps`) |
| `env/environment.macos-arm64.yml`, `env/environment.windows.yml` | solved environments for macOS (Apple silicon) and native Windows (not bit-reproducible; see Install by platform) |
| `env/install_pixel2gene.sh`, `core/check_env.py`, `core/check_pillow_decoder.py` | installer and checks |
| `core/repro_config.sh`, `core/repro_config.py` | thread counts and seeds; per-step thread pinning and logging |
| `env/environment.pixel2gene_r2.*`, `env/requirements.pixel2gene_r2.lock.txt` | record of the earlier env `pixel2gene_r2` (MKL), in which the benchmark results of Nov 2026 were produced |

### Pinned on purpose

| Component | Pinned to | What depends on it |
|---|---|---|
| JPEG decoder | Pillow 10.2.0 PyPI wheel with bundled libjpeg-turbo, not conda-forge Pillow (IJG libjpeg 9) | Decoded H&E pixels, and therefore the HIPT embeddings |
| BLAS | numpy, scipy and scikit-learn: OpenBLAS 0.3.20 (`libopenblas=0.3.20=pthreads_h78a6416_1`; `libblas`/`libcblas`/`liblapack` `3.9.0=15_linux64_openblas`). MKL 2023.2.0 is installed only because PyTorch (pytorch channel) links it for its own CPU operations. OpenMP: `llvm-openmp` 15.0.7. | KMeans and GaussianMixture results (scikit-learn 1.3.2): HistoSweep tissue mask, histology QC clusters, training and fold masks |
| Threads | `repro_config.sh` (table below) | Same as BLAS |
| Seeds | `repro_config.sh` (downsampling, HistoSweep GMM, features, QC KMeans, training, Fig. 2c base clustering) | Every random step; none is left to a library default |
| numpy | 1.23.5 | Order of genes with equal total UMI in `select_genes_heg.py` with `--tie_break legacy` |

### Threads: part of the reproducibility contract

The four thread variables (`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `NUMEXPR_NUM_THREADS`) are set to `P2G_THREADS=96`. They are conda env variables, and the drivers export them too. 96 is transgene2's number of logical CPUs (2 sockets × 24 cores × 2 hardware threads).

In addition, each step pins the thread pools of its own process after all its imports (`repro_config.pin_threads()`): torch's intra-op threads with `torch.set_num_threads`, every other pool with threadpoolctl. The values are the pools that were in effect in the passing run on transgene2:

| Step (process) of `preprocess_pipeline.sh` | OpenBLAS 0.3.20 | LLVM OpenMP (scikit-learn) | torch | Bundled pools |
|---|---|---|---|---|
| `preprocess_get_mask_hs.py` (tissue_hs, HistoSweep) | 96 | 96 | — | scikit-image GNU OpenMP 96; opencv OpenBLAS 1 |
| `preprocess_get_mask_locs.py`, `preprocess_get_mask_combined.py`, `preprocess_compute_umi.py`, `preprocess_select_genes.py`, `preprocess_exp1_baseline_umi_filter.py` | 96 | not loaded | — | — |
| `extract_features.py` (features; imports torch) | 96 | 48 | 48 | scikit-image GNU OpenMP 96; opencv OpenBLAS 1 |
| `preprocess_cluster_masked_predict.py` (clusters; imports torch) | 96 | 48 | 48 | scikit-image GNU OpenMP 96; opencv OpenBLAS 1 |
| `preprocess_generate_kfold_masks_from_mask.py` (folds) | 96 | 96 | — | — |
| `impute_filter_train.py` (training) | 96 | 48 | 48 | scikit-image GNU OpenMP 96; opencv OpenBLAS 1 |

Where torch is imported, it sets the shared LLVM OpenMP pool to its own intra-op count, 48 (transgene2's physical cores). This is why the torch-importing steps run OpenMP at 48. `pin_threads()` gives torch the same count before pinning the pools, so that torch's lazy initialisation cannot change it later.

The effective pools of every step are logged in the `threads` column of `preprocess_log.tsv` and of `training_log.tsv`.

- Results can change if these counts are lowered (or changed at all). The OpenMP clustering loops split their floating-point sums by thread.
- On a machine with fewer cores, the pipeline still runs correctly, only slower. But identical results are guaranteed only on the reference machine, because a library can cap a pool at the hardware it finds. Compare the logged `threads` column with the reference run's.

**Gene lists.** For the paper datasets, use the deposited gene lists too. With numpy 1.25 or later on a CPU with AVX-512, `select_genes_heg.py` puts the same genes in the top 300 and top 1000 but orders genes with tied totals differently.

## Histology features: choosing an encoder

`python core/extract_features.py --encoder {hipt,uni,virchow2} --prefix DIR/ [--out DIR/]` reads `DIR/he.jpg`, which
must be at 0.5 µm/px. It writes `embeddings-<encoder>.pickle` plus a `.json` sidecar (method, layout of the dims, model
ID and weights md5, precision, forward passes, timings, GPU, peak memory, md5s) on the 16-px (8 µm) superpixel grid.
Train with `--emb_type <encoder>`. The encoders are defined in `core/features/registry.py`; adding another ViT foundation
model is one registry entry.

| encoder | features per superpixel | weights | when to use |
|---|---|---|---|
| `hipt` (default) | 192 ViT-4K + 384 ViT-256 tokens + 3 RGB = 579 | `weights/hipt/` (public HIPT DINO weights) | the paper's model; its output is byte-identical to the paper embeddings |
| `uni` | patch token 1024 + tile CLS 1024 + RGB 3 = 2051 | UNI v1, **gated**: request access at huggingface.co/MahmoodLab/UNI, download `pytorch_model.bin` into `weights/uni/` (or pass `--ckpt_dir`) | encoder comparison |
| `virchow2` | patch token 1280 + tile CLS 1280 + RGB 3 = 2563 | paige-ai/Virchow2, **gated** (CC-BY-NC-ND 4.0): request access, `huggingface-cli login`, download `config.json` and `model.safetensors` into `weights/virchow2/`; read from there, no network | encoder comparison |

All weights live in `weights/` (not in git; layout and download commands in `weights/README.md`). A worktree needs a
link to it, or set `P2G_WEIGHTS` to the folder.

**How the tiled encoders map onto the grid:**
- **Tiles:** UNI and Virchow2 use 16 shifted tilings. Each patch token covers exactly one superpixel; for Virchow2,
  256-px tiles are resized to 224 so that its 14-px tokens match.
- **Preprocessing:** each model card's own transform.
- **Precision:** fp32 with TF32 off.

The HIPT computation is unchanged: `features/hipt_extract.py`, the former `extract_features.py`. Its old command line,
`extract_features.py PREFIX ...` as used by the preprocessing pipeline, still writes `embeddings-hipt-raw.pickle` and
`embeddings-hipt-smooth.pickle`.

**Use one environment for all three:** `pixel2gene`. The decoded H&E pixels, and therefore the features,
depend on the JPEG decoder (Pillow 10.2.0 PyPI wheel, libjpeg-turbo); see the table above.

**Earlier names:**
- `hipt_raw`, `uni_tile` and `virchow2_tile` still load the same features.
- `hipt_smooth` is the smoothed HIPT, which was `hipt` before 2026-11-21.
- The revision-1 extractors (`uni.py`, `virchow2.py`) are no longer in this repository. Their outputs still load as
  `uni_legacy` and `virchow2_legacy`. The scripts are in the revision-1 repository and in tag `pre-cleanup-r2`
  (`legacy/`).

## Running a dataset

Edit `demo/config.sh` (inputs, work folder, ST_TECH, encoder, folds, LSF), then:

```bash
bash run_pixel2gene.sh              # preprocess, train, predict + combine on this GPU node
bash demo/submit_lsf.sh             # the same as chained LSF jobs (or: bash run_pixel2gene.sh --lsf)
```

The steps are plain scripts in `demo/` (`preprocess.sh`, `train.sh`, `predict.sh`); see `demo/README.md`.
Per-location uncertainty, after the combine: `python demo/uncertainty.py` (`uncertainty_quantification/README.md`).
`core/preprocess_pipeline.sh <prefix> [override.sh]` runs the preprocessing in place on a prefix.
