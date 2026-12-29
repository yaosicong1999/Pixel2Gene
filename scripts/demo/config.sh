# demo/config.sh: the settings of one dataset, the only file to edit per dataset. For another dataset, copy it
# (e.g. demo/config_mb.sh) and pass CONFIG=demo/config_mb.sh. Read by demo/*.sh and run_pixel2gene.sh.

# example values: replace for your dataset
DATASET=crcp2d                                                                  # label for logs and LSF job names
DATA=/project/pixel2gene/data_revision2/visiumhd/CRC-P2-downsampled/            # dataset folder (demo/paths.sh: layout)
INPUT=${DATA}inputs/                   # raw inputs: cnts.parquet, locs.tsv, he.jpg at 0.5 um/px, radius.txt
S=${DATA}preprocess/                   # preprocessing: input copies, features, masks, folds (shared by both modes)
MODE=${MODE:-in_sample}                # in_sample: train on this sample | cross_sample: predict it with SOURCE's models
SOURCE=${SOURCE:-}                     # cross_sample: label of the model's sample, e.g. xenium-CRC-P2 (folder name)
ST_TECH=sequencing                     # sequencing (Visium HD ...) | imaging (Xenium ...)
UMI_PERCENTILE=30                      # QC: per cluster, drop bins below this UMI percentile (sequencing 30, imaging 70)
QC_MASK=${QC_MASK:-umi}                # umi: the UMI QC mask | random_matched: ablation control, same size per cluster, random bins
ENCODER=${ENCODER:-hipt}               # model features: hipt | uni | virchow2 (the QC clustering always uses hipt)
EPOCHS=300                             # training epochs per fold
LOSS=${LOSS:-mse}                      # mse (the method) | nb: loss ablation, NB likelihood of raw counts (letter R2#1)
N_FOLDS=10                             # spatial folds of the QC mask
FOLDS=${FOLDS-$(seq -s ' ' 0 $((N_FOLDS - 1)))}   # folds to train / predict (default all; FOLDS=0 for one fold)
CONDA_SH=$HOME/miniconda3/etc/profile.d/conda.sh   # conda's shell setup
CONDA_ENV=pixel2gene       # the locked environment
LOGDIR=${S}logs/                       # preprocessing logs (train / predict / UQ: <mode folder>/logs/)
WEIGHTS_DIR=${WEIGHTS_DIR-}            # qc_train_<ENCODER>/ of a finished run: its fold models are copied into this
                                       # run's mode folder instead of training (empty: train; required for cross_sample)

# genes: one ranking of the input counts (core/preprocess_select_genes.py: top by total UMI + top by raw-count variance);
# each set is cut to the set above it (prints "requested N, kept K"); gene lists are in total-UMI order, ties by name
N_TRAIN_HEG=${N_TRAIN_HEG-3000}        # training genes: top N by total UMI ...
N_TRAIN_HVG=${N_TRAIN_HVG-1000}        # ... plus top N by variance
PRED_GENES_FILE=${PRED_GENES_FILE-}    # predicted genes from a file (wins over the numbers); all three empty: every training gene
N_PRED_HEG=${N_PRED_HEG-}              # or: predicted genes by the rule on the input, top N by total UMI ...
N_PRED_HVG=${N_PRED_HVG-}              # ... plus top N by variance
MAX_PRED_GENES=${MAX_PRED_GENES-3000}  # at most this many predicted genes, the first by total UMI (demo/predict.sh, baselines/)
EVAL_GENES_FILE=${EVAL_GENES_FILE-}    # evaluation genes from a file (wins); all three empty: every gene predicted by all runs
N_EVAL_HEG=${N_EVAL_HEG-300}           # or: evaluation genes by the rule on the input (CRC-P2-D: 300 + 300) ...
N_EVAL_HVG=${N_EVAL_HVG-300}           # ... then only genes predicted by every run (evaluation/run_evaluation.sh)
SPROD_GENES_FILE=${SPROD_GENES_FILE-}  # baselines/ sprod: genes Sprod runs on (empty: the predicted genes)

# LSF: used only by demo/submit_lsf.sh
LSF_CPU_QUEUE=mingyao_normal           # combine job
LSF_GPU_QUEUE=mingyaogpu               # preprocess, train and predict jobs
LSF_GPU_HOST=transgene2                # GPU host (the masks are identical to the reference run only there)
LSF_SLOTS=8                            # cores per job
LSF_MEM_PREPROCESS=110000              # MB
LSF_MEM_TRAIN=130000                   # MB per fold (CRC-P2, 3,000 genes: peak 115-120 GB)
LSF_MEM_PREDICT=32000                  # MB per fold
LSF_MEM_COMBINE=32000                  # MB
LSF_MEM_UNCERTAINTY=32000              # MB (STEPS="... uncertainty"; CRC-P2-downsampled, 3,000 genes: peak 14 GB)
