#!/bin/bash
# demo/predict.sh: predict with each fold model on this GPU node, then combine the folds.
#   [CONFIG=demo/config.sh] [FOLDS="0 1"] [COMBINE=0] [ENCODER=uni] bash demo/predict.sh
# Needs:    demo/train.sh done for FOLDS.
# Produces: PRED_DIR/qc_fold_<k>/ per fold (PRED_DIR in demo/paths.sh); with COMBINE=1 (default) and all N_FOLDS folds
#           predicted, the combined maps in PRED_DIR/qc/ and, before the per-fold maps are removed, the predictions at
#           the test-fold superpixels of S in qc/oof/ (input of demo/uncertainty.py): in_sample, the value of the one
#           model not trained there; cross_sample, the combined map (OOF_SOURCE). Logs in OUT_LOGDIR.
# The models are read from TRAIN_DIR (demo/train.sh; cross_sample: copied there from WEIGHTS_DIR); the features, from S.
# A fold already predicted is skipped; so is a combine whose output exists.
set -euo pipefail
CONFIG=${CONFIG:-$(cd "$(dirname "$0")" && pwd)/config.sh}
source "${CONFIG}"
source "$(cd "$(dirname "$0")" && pwd)/paths.sh"
CORE=$(cd "$(dirname "$0")/../core" && pwd)
set +u; source "${CONDA_SH}"; conda activate "${CONDA_ENV}"; set -u
set -a; source "${CORE}/repro_config.sh"; set +a
export OMP_NUM_THREADS=${P2G_THREADS} OPENBLAS_NUM_THREADS=${P2G_THREADS} MKL_NUM_THREADS=${P2G_THREADS} NUMEXPR_NUM_THREADS=${P2G_THREADS}
export PYTHONHASHSEED CUBLAS_WORKSPACE_CONFIG MPLBACKEND=Agg
cd "${CORE}"
mkdir -p "${OUT_LOGDIR}"
# the env must meet the reproducibility contract (an older env of the same name would otherwise run silently)
echo "[$(date '+%F %T')] env check: ${CONDA_ENV} ($(command -v python))"
python check_env.py
COMBINE=${COMBINE:-1}
PRED=${PRED_DIR}

# predicted genes: PRED_GENES_FILE, else the training-gene rule on INPUT with N_PRED_HEG / N_PRED_HVG, else every
# training gene; then only the models' training genes, at most MAX_PRED_GENES (the first by total UMI). The models'
# genes: in_sample, this sample's gene-names.txt; cross_sample, the source's (TRAIN_DIR/qc_fold_0/train-gene-names.txt)
MODEL_GENES=${S}gene-names.txt
if [ "${MODE}" = cross_sample ]; then
    MODEL_GENES=${TRAIN_DIR}qc_fold_0/train-gene-names.txt
    [ -f "${MODEL_GENES}" ] || { echo "[ERROR] no ${MODEL_GENES}: run demo/train.sh (copies WEIGHTS_DIR) first" >&2; exit 1; }
fi
MAX_PRED_GENES=${MAX_PRED_GENES:-3000}
mkdir -p "${PRED}"
REQ=()
if [ -n "${PRED_GENES_FILE:-}" ]; then
    REQ=(--requested "${PRED_GENES_FILE}")
elif [ -n "${N_PRED_HEG:-}${N_PRED_HVG:-}" ]; then
    sel="${PRED}selection/gene-names-heg${N_PRED_HEG:-0}-hvg${N_PRED_HVG:-0}.txt"
    if [ ! -f "${sel}" ]; then
        mkdir -p "${PRED}selection"
        python preprocess_select_genes.py "${INPUT}" --n_heg "${N_PRED_HEG:-0}" --n_hvg "${N_PRED_HVG:-0}" --out "${sel}"
    fi
    REQ=(--requested "${sel}")
fi
python select_gene_set.py --above "${MODEL_GENES}" "${REQ[@]}" --max_genes "${MAX_PRED_GENES}" --label "predicted genes" --out "${PRED}genes-to-predict.txt"

for f in ${FOLDS}; do
    echo "[$(date '+%F %T')] predict with fold ${f} (${ENCODER})"
    if [ -f "${PRED}qc_fold_${f}/predict-gene-names.txt" ]; then
        echo "skip fold ${f}"
        continue
    fi
    bash run_with_metrics.sh "${OUT_LOGDIR}predict_${f}" bash run_predict_kfolds.sh "${S}" "${TRAIN_DIR}" "${PRED}" qc "${f}" "${ENCODER}" "" "${PRED}genes-to-predict.txt" "${MAX_PRED_GENES}"
done

if [ "${COMBINE}" = 1 ]; then
    n=0
    for k in $(seq 0 $((N_FOLDS - 1))); do
        if [ -f "${PRED}qc_fold_${k}/predict-gene-names.txt" ]; then n=$((n + 1)); fi
    done
    if [ -f "${PRED}qc/predict-gene-names.txt" ]; then
        echo "[$(date '+%F %T')] combine skipped: ${PRED}qc/ exists"
    elif [ "${n}" = "${N_FOLDS}" ]; then
        echo "[$(date '+%F %T')] combine: mean of the ${N_FOLDS} fold predictions -> ${PRED}qc/ (oof/: ${OOF_SOURCE})"
        bash run_with_metrics.sh "${OUT_LOGDIR}combine" bash run_combine_folds.sh "${S}" "${PRED}" qc "${OOF_SOURCE}"
    else
        echo "[$(date '+%F %T')] combine skipped: ${n} of ${N_FOLDS} fold predictions exist"
    fi
fi
echo "[$(date '+%F %T')] prediction done"
