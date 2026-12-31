#!/bin/bash
# Runs in the caller's environment (pixel2gene); it used to switch to istar.
set -e
# Threads and seeds: repro_config.sh (also conda env variables of pixel2gene)
CODE_DIR=$(cd "$(dirname "$0")" && pwd)
set -a; source "${CODE_DIR}/repro_config.sh"; set +a
export OMP_NUM_THREADS=${P2G_THREADS} OPENBLAS_NUM_THREADS=${P2G_THREADS} MKL_NUM_THREADS=${P2G_THREADS} NUMEXPR_NUM_THREADS=${P2G_THREADS}
export PYTHONHASHSEED CUBLAS_WORKSPACE_CONFIG
export CUDNN_WORKSPACE_LIMIT_IN_MB=4096

data_pref=$1
output_dir=$2
mask_pref=$3
oof_source=${4:-fold}   # fold (in-sample) | mean (cross-sample): see combine_kfolds.py --oof_source
echo "data_pref: $data_pref"
echo "output_dir: $output_dir"
echo "mask_pref: $mask_pref"
echo "oof_source: $oof_source"

python combine_kfolds.py --data_pref=${data_pref} --output=${output_dir} --mask_pref=${mask_pref} --oof_source=${oof_source}