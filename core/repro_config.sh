# Reproducibility settings of the Pixel2Gene pipeline: the one place for thread counts and seeds.
# Same machine + the pixel2gene environment + these settings -> identical outputs.
#
# Sourced (set -a) by preprocess_pipeline.sh, run_train_kfolds.sh, run_predict_kfolds.sh and
# run_combine_folds.sh; read by repro_config.py, which gives the seed arguments of the Python
# scripts their defaults. Format: KEY=VALUE, one per line, no spaces and no shell expansion,
# so that Python can parse it too.

# ---- threads: OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, MKL_NUM_THREADS and NUMEXPR_NUM_THREADS
# are all set to this value (here, at the top of the drivers, and as conda env variables).
P2G_THREADS=96
# ---- thread pools pinned inside each step's process (repro_config.pin_threads, after all imports).
# Values = the pools in effect in the passing run (transgene2, 2026-11-16), measured with threadpoolctl.
THREADS_OPENBLAS=96          # OpenBLAS 0.3.20 (numpy, scipy, scikit-learn)
THREADS_OPENMP=96            # LLVM OpenMP (scikit-learn) in processes that do not import torch
THREADS_OPENMP_TORCH=48      # LLVM OpenMP in processes that import torch (torch sets it to its intra-op count)
THREADS_TORCH=48             # torch.set_num_threads (intra-op), where torch is imported
THREADS_GOMP=96              # GNU OpenMP bundled with scikit-image (loaded by HistoSweep and torch-importing steps)
THREADS_OPENCV_OPENBLAS=1    # OpenBLAS bundled with opencv-python

# ---- process-level determinism
PYTHONHASHSEED=0                 # str/bytes hashing (set iteration order)
CUBLAS_WORKSPACE_CONFIG=:4096:8  # required for deterministic cuBLAS (training, prediction)

# ---- seeds (every random step of the pipeline; none is left to a library default)
SEED_DOWNSAMPLING=0      # downsampling.py --seed: np.random.RandomState (gamma per bin, multinomial)
SEED_HISTOSWEEP_GMM=45   # preprocess_get_mask_hs.py: HistoSweep texture GaussianMixture(4) random_state
N_INIT_HISTOSWEEP_GMM=1  #   its n_init
SEED_FEATURES=0          # extract_features.py: np.random.seed / torch.manual_seed (HIPT is deterministic)
SEED_QC_KMEANS=0         # cluster_hist.py: KMeans(k=15) random_state, QC clusters of the training mask
N_INIT_QC_KMEANS=10      #   its n_init
SEED_TRAINING=0          # run_train_kfolds.sh: base seed; fold f trains with SEED_TRAINING*100+f
                         #   (pl.seed_everything(workers=True): weight init, DataLoader shuffling)
SEED_FIG2C_MBKM=0        # cluster_cnts_tree.py, cluster_pickle_tree.py: MiniBatchKMeans(50) random_state
N_INIT_FIG2C_MBKM=3      #   its n_init

# ---- standard preprocessing (preprocess_pipeline.sh): every value below is passed explicitly to its step
# tissue mask = HistoSweep mask AND superpixels holding exactly one bin (locs mask)
HS_PATCH_SIZE=16             # HistoSweep superpixel size (pixels)
HS_DENSITY_THRESH=100
HS_CLEAN_BACKGROUND=1
HS_MIN_SIZE=10
HS_GLCM_LEVELS=64
# QC clustering: MiniBatchKMeans fitted on the tissue mask, predicted for every pixel
QC_FEATURES=raw              # raw | smooth: HIPT embeddings used for the QC clustering
QC_N_CLUSTERS=30
SEED_QC_MBKM=0               # MiniBatchKMeans random_state
N_INIT_QC_MBKM=3             # MiniBatchKMeans n_init
QC_MBKM_BATCH_SIZE=1024      # MiniBatchKMeans batch_size (the scikit-learn 1.3 default, made explicit)
# QC filter: per cluster, keep bins with UMI > the QC_UMI_PERCENTILE-th percentile of the cluster's non-zero UMI
# (zeros always dropped). The percentile depends on the platform type, which every run must state: there is no default.
#   ST_TECH=sequencing  sequencing-based ST (Visium HD, ...): QC_UMI_PERCENTILE_SEQUENCING (keep the top 70% per cluster)
#   ST_TECH=imaging     imaging-based ST (Xenium, ...):      QC_UMI_PERCENTILE_IMAGING (keep the top 30% per cluster)
# ST_TECH and QC_UMI_PERCENTILE are deliberately not set in this file: give them in the override file
# (preprocess_pipeline.sh <prefix> <override.sh>) or in the environment. preprocess_pipeline.sh stops if ST_TECH is
# unset, unless QC_UMI_PERCENTILE is given explicitly; an explicit QC_UMI_PERCENTILE overrides the ST_TECH value.
QC_UMI_PERCENTILE_SEQUENCING=30
QC_UMI_PERCENTILE_IMAGING=70
QC_PERCENTILE_METHOD=linear  # numpy.percentile method (explicit; numpy's default)
# folds: GroupKFold over FOLD_BLOCK_SIZE x FOLD_BLOCK_SIZE superpixel blocks of the QC mask
FOLD_METHOD=block_yx         # fixed: one group per block, id "row_col" (preprocess_generate_kfold_masks_from_mask.py);
                             #   the paper2025 ids exist only in the Fig. 2 flow (preprocess_pipeline_fig2.sh)
FOLD_BLOCK_SIZE=8
N_FOLDS=10
MASK_PREF=qc                 # mask-small-qc.png, mask-small-qc_{train,test}_fold_k.png (run_train_kfolds.sh mask_pref)
