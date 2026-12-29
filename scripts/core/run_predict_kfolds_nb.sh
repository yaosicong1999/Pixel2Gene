#!/bin/bash
set -euo pipefail

export CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDNN_WORKSPACE_LIMIT_IN_MB=4096

device="cuda"   # "cuda" or "cpu"

if [ "$#" -lt 6 ] || [ "$#" -gt 7 ]; then
    echo "Usage: $0 <pref_predict> <output_train> <output_predict> <mask_pref> <fold_idx> <emb_type> [n_top]"
    exit 1
fi

pref_predict=$1
output_train=$2
output_predict=$3
mask_pref=$4
fold_idx=$5
emb_type=$6
n_top="${7:-}"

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
    python revision_impute_filter_predict_nb.py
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

echo "Running command:"
printf '  %q' "${cmd[@]}"
echo

CUDA_VISIBLE_DEVICES=0 "${cmd[@]}"