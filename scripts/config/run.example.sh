# Example config of run_pixel2gene.sh (README, "Running a dataset"). Copy it next to your data, edit, then:
#   bash run_pixel2gene.sh --config my_run.sh --dry-run      # prints every command (demo/: the same steps written out)
#   bash run_pixel2gene.sh --config my_run.sh                # submits the LSF jobs
# Format: KEY=VALUE, no spaces, no quotes, no shell expansion (the Python steps read this file too).
# Any key of repro_config.sh (seeds, thread counts, HistoSweep, QC clustering, folds, gene numbers) can be set here
# and then wins over repro_config.sh; leave them out to keep the standard values.

# ---- the run
RUN_NAME=my_dataset_hipt                      # LSF job names, run record
INPUT_PREF=/project/pixel2gene/my_dataset/inputs/   # raw inputs: cnts.parquet, locs.tsv|.parquet, radius.txt, and he.jpg
                                              #   at 0.5 um/px (or he-raw.jpg + pixel-size-raw.txt); never modified
WORK_DIR=/project/pixel2gene/my_dataset/run_hipt/   # created by the run: prefix/ (copied inputs + preprocessing),
                                              #   prefix/<MASK_PREF>_train_<ENCODER>/, prefix/<MASK_PREF>_self_predict_<ENCODER>/,
                                              #   run_record/
UM_PER_PX=0.5                                 # resolution of he.jpg (the pipeline works at 0.5 um/px)

# ---- code and environment (they stay in home)
#CODE_DIR=$HOME/ssh_remote/pixel2gene_revision2/scripts  # default: the folder of the run_pixel2gene.sh you call
CONDA_SH=$HOME/miniconda3/etc/profile.d/conda.sh
CONDA_ENV=pixel2gene              # the only accepted env (checked: libjpeg-turbo, OpenBLAS 0.3.20, torch 2.4.1)
# model weights (HIPT, UNI, Virchow2): scripts/weights/ (weights/README.md), or the folder in P2G_WEIGHTS
ALLOW_DIRTY=0                                 # 1 = allow uncommitted code changes (recorded in run_record/run_info.tsv)

# ---- platform and model
ST_TECH=sequencing                            # sequencing (Visium HD ...; QC keeps the top 70% per cluster) | imaging
                                              #   (Xenium ...; keeps the top 30%). Required unless QC_UMI_PERCENTILE is set.
#QC_UMI_PERCENTILE=30                         # explicit percentile; overrides ST_TECH
ENCODER=hipt                                  # hipt (raw HIPT, 579-d) | uni | virchow2: model input features
#QC_ENCODER=hipt                              # features of the QC clustering: hipt for every ENCODER (set only to override)
EPOCHS=300
SEED_TRAINING=0                               # fold f trains with SEED_TRAINING*100+f
#N_FOLDS=10                                   # repro_config.sh default

# ---- combine: reliability outputs (only with the code of branch repro/reliability-outputs; leave empty otherwise)
RELIABILITY_SCALES=
WRITE_HYBRID=0
KEEP_FOLD_MAPS=0

# ---- optional stage 10: a script called as  bash EVAL_SCRIPT <prefix> <combined predictions dir>
EVAL_SCRIPT=

# ---- LSF
LSF_GPU_QUEUE=mingyaogpu
LSF_GPU_HOST=transgene2                       # reference host: the masks are only guaranteed identical there
LSF_CPU_QUEUE=mingyao_normal
LSF_PRE_SLOTS=8
LSF_PRE_MEM_MB=110000                         # stages 1-6 (CRC-P2: about 25 GB; features on the GPU)
LSF_TRAIN_SLOTS=8                             # stages 7-8: one array element per fold trains, then predicts
LSF_TRAIN_MEM_MB=130000                       # per fold (CRC-P2, 3,000 genes: peak RSS 115-120 GB)
LSF_PREDICT_SLOTS=8                           # only for --stage predict on its own
LSF_PREDICT_MEM_MB=32000                      # per fold (CRC-P2: 5-14 GB)
LSF_COMBINE_SLOTS=8
LSF_COMBINE_MEM_MB=32000
