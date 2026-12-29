#!/bin/bash
# demo/submit_lsf.sh: submit the whole pipeline to our LSF cluster in one command.
#   [CONFIG=demo/config.sh] [STEPS="preprocess train predict"] [FOLDS="0 1"] bash demo/submit_lsf.sh
# Jobs: preprocess (GPU) -> train fold k (GPU, one job per fold) -> predict fold k (GPU) -> combine (CPU, after all
# predict jobs) [-> uncertainty (CPU, demo/uncertainty.py, only if STEPS lists it)]. STEPS selects the steps to submit;
# a step left out adds no dependency. Logs: preprocess in LOGDIR, the others in OUT_LOGDIR (demo/paths.sh), <step>.%J.out/.err.
# MODE=cross_sample SOURCE=<label> WEIGHTS_DIR=<source qc_train_<ENCODER>/>: predict this sample with another sample's
# models (loaded into the cross_sample folder; preprocess must be done, so STEPS="train predict uncertainty").
# With WEIGHTS_DIR, the train jobs only load the models (copy them in): CPU queue, little memory.
# AFTER="done(<job>)": an LSF dependency for the first step submitted (e.g. train after a separate features job).
set -euo pipefail
DEMO=$(cd "$(dirname "$0")" && pwd)
CONFIG=$(realpath "${CONFIG:-${DEMO}/config.sh}")
source "${CONFIG}"
source "${DEMO}/paths.sh"
STEPS=${STEPS:-"preprocess train predict"}
AFTER=${AFTER:-}
mkdir -p "${LOGDIR}" "${OUT_LOGDIR}"
ENV="CONFIG=${CONFIG} ENCODER=${ENCODER} MODE=${MODE} SOURCE=${SOURCE} WEIGHTS_DIR=${WEIGHTS_DIR:-}"
TAG=${DATASET}
if [ "${MODE}" = cross_sample ]; then TAG="${DATASET}_from_${SOURCE}"; fi
echo "mode ${MODE}${SOURCE:+ (models of ${SOURCE})}: results in ${OUT}"
GPU="-q ${LSF_GPU_QUEUE} -m ${LSF_GPU_HOST} -gpu num=1 -n ${LSF_SLOTS}"

# -----------------------------
# preprocess
# -----------------------------
jid_pre=""
if [[ " ${STEPS} " == *" preprocess "* ]]; then
    jid_pre=$(
        bsub ${GPU} -R "rusage[mem=${LSF_MEM_PREPROCESS}]" ${AFTER:+-w "${AFTER}"} \
            -J "${DATASET}_preprocess" \
            -o "${LOGDIR}preprocess.%J.out" \
            -e "${LOGDIR}preprocess.%J.err" \
            "CONFIG=${CONFIG} ENCODER=${ENCODER} bash ${DEMO}/preprocess.sh" \
        | awk '{print $2}' | tr -d '<>'
    )
    echo "Submitted preprocess job: ${jid_pre}"
fi

# -----------------------------
# train: one job per fold, after preprocess
# -----------------------------
declare -A jid_train=()
if [[ " ${STEPS} " == *" train "* ]]; then
    for k in ${FOLDS}; do
        dep="${AFTER}"
        [ -n "${jid_pre}" ] && dep="done(${jid_pre})"
        res=(${GPU} -R "rusage[mem=${LSF_MEM_TRAIN}]")
        if [ -n "${WEIGHTS_DIR:-}" ]; then res=(-q "${LSF_CPU_QUEUE}" -n 1 -R "rusage[mem=4000]"); fi   # load only
        jid_train[$k]=$(
            bsub "${res[@]}" ${dep:+-w "${dep}"} \
                -J "${TAG}_train_${k}" \
                -o "${OUT_LOGDIR}train_${k}.%J.out" \
                -e "${OUT_LOGDIR}train_${k}.%J.err" \
                "${ENV} FOLDS=${k} bash ${DEMO}/train.sh" \
            | awk '{print $2}' | tr -d '<>'
        )
        echo "Submitted train job fold ${k}: ${jid_train[$k]}"
    done
fi

# -----------------------------
# predict: one job per fold, after its training; then the combine, after all predict jobs
# -----------------------------
if [[ " ${STEPS} " == *" predict "* ]]; then
    all=""
    for k in ${FOLDS}; do
        dep="${AFTER}"
        if [ -n "${jid_train[$k]:-}" ]; then dep="done(${jid_train[$k]})"; elif [ -n "${jid_pre}" ]; then dep="done(${jid_pre})"; fi
        jid=$(
            bsub ${GPU} -R "rusage[mem=${LSF_MEM_PREDICT}]" ${dep:+-w "${dep}"} \
                -J "${TAG}_predict_${k}" \
                -o "${OUT_LOGDIR}predict_${k}.%J.out" \
                -e "${OUT_LOGDIR}predict_${k}.%J.err" \
                "${ENV} FOLDS=${k} COMBINE=0 bash ${DEMO}/predict.sh" \
            | awk '{print $2}' | tr -d '<>'
        )
        echo "Submitted predict job fold ${k}: ${jid}"
        all="${all:+${all} && }done(${jid})"
    done
    jid_combine=$(
        bsub -q "${LSF_CPU_QUEUE}" -n "${LSF_SLOTS}" -R "span[hosts=1] rusage[mem=${LSF_MEM_COMBINE}]" ${all:+-w "${all}"} \
            -J "${TAG}_combine" \
            -o "${OUT_LOGDIR}combine.%J.out" \
            -e "${OUT_LOGDIR}combine.%J.err" \
            "${ENV} FOLDS= COMBINE=1 bash ${DEMO}/predict.sh" \
        | awk '{print $2}' | tr -d '<>'
    )
    echo "Submitted combine job: ${jid_combine}"
fi

# -----------------------------
# uncertainty (optional): after the combine, which saves the out-of-fold predictions it needs
# -----------------------------
if [[ " ${STEPS} " == *" uncertainty "* ]]; then
    dep="${AFTER}"
    [ -n "${jid_combine:-}" ] && dep="done(${jid_combine})"
    jid_uq=$(
        bsub -q "${LSF_CPU_QUEUE}" -n "${LSF_SLOTS}" -R "span[hosts=1] rusage[mem=${LSF_MEM_UNCERTAINTY}]" ${dep:+-w "${dep}"} \
            -J "${TAG}_uncertainty" \
            -o "${OUT_LOGDIR}uncertainty.%J.out" \
            -e "${OUT_LOGDIR}uncertainty.%J.err" \
            "set +u; source ${CONDA_SH}; conda activate ${CONDA_ENV}; ${ENV} python ${DEMO}/uncertainty.py --workers ${LSF_SLOTS} ${UQ_ARGS:-}" \
        | awk '{print $2}' | tr -d '<>'
    )
    echo "Submitted uncertainty job: ${jid_uq}"
fi
