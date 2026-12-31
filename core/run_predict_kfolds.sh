#!/bin/bash
set -euo pipefail
# Threads and seeds: repro_config.sh (also conda env variables of pixel2gene)
CODE_DIR=$(cd "$(dirname "$0")" && pwd)
set -a; source "${CODE_DIR}/repro_config.sh"; set +a
export OMP_NUM_THREADS=${P2G_THREADS} OPENBLAS_NUM_THREADS=${P2G_THREADS} MKL_NUM_THREADS=${P2G_THREADS} NUMEXPR_NUM_THREADS=${P2G_THREADS}
export PYTHONHASHSEED CUBLAS_WORKSPACE_CONFIG
export CUDNN_WORKSPACE_LIMIT_IN_MB=4096

device="cuda"   # "cuda" or "cpu"

if [ "$#" -lt 6 ] || [ "$#" -gt 9 ]; then
    echo "Usage: $0 <pref_predict> <output_train> <output_predict> <mask_pref> <fold_idx> <emb_type> [n_top] [genes_file] [max_genes]"
    exit 1
fi

pref_predict=$1
output_train=$2
output_predict=$3
mask_pref=$4
fold_idx=$5
emb_type=$6
n_top="${7:-}"
genes_file="${8:-}"   # predict only these genes (within the training genes); empty: every training gene
max_genes="${9:-}"    # at most this many, the first by total UMI; empty: impute_filter_predict.py's default (3000)

echo "pref_predict: $pref_predict"
echo "output_train: $output_train"
echo "output_predict: $output_predict"
echo "mask_pref: $mask_pref"
echo "fold_idx: $fold_idx"
echo "emb_type: $emb_type"
if [ -n "$n_top" ]; then
    echo "n_top: $n_top"
else
    echo "n_top: None (use Python default)"
fi

cmd=(
    python impute_filter_predict.py
    "$pref_predict"
    "--output_train=${output_train}${mask_pref}_fold_${fold_idx}/"
    "--output_predict=${output_predict}${mask_pref}_fold_${fold_idx}/"
    "--device=${device}"
    "--emb_type=${emb_type}"
)

if [ -n "$n_top" ]; then
    if ! [[ "$n_top" =~ ^[0-9]+$ ]]; then
        echo "Error: n_top must be a positive integer, got '$n_top'"
        exit 1
    fi
    if [ "$n_top" -le 0 ]; then
        echo "Error: n_top must be > 0, got '$n_top'"
        exit 1
    fi
    cmd+=("--n_top=${n_top}")
fi
[ -n "$genes_file" ] && cmd+=("--genes_file=${genes_file}")
[ -n "$max_genes" ] && cmd+=("--max_genes=${max_genes}")

python repro_config.py   # settings and effective threads of this run
echo "Running command:"
printf '  %q' "${cmd[@]}"
echo

CUDA_VISIBLE_DEVICES=0 "${cmd[@]}"