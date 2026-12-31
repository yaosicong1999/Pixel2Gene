#!/bin/bash
# evaluation/run_icc_shared.sh: Supp. Fig. 2a ICC with one shared grouping, the Fig. 2c clusters of the original data
# (evaluation/icc_shared_labels.py), for the CRC-P2-downsampled evaluation of evaluation/run_evaluation.sh (NMI=1).
# Same genes (<E>/eval-gene-names.txt), truth, domain and mask as that run; labels <E>/nmi/seed0/labels/original.pickle
# (seeds 1-4 reuse them). Models whose folder is missing are skipped and printed. Both PCA choices are written.
#   D=<dataset folder> TRUTH=<inputs_original/ prefix> [E=<evaluation folder>] [MASK=<mask png>] [OUT=<dir>] bash paper/evaluation/run_icc_shared.sh
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
D=${D:?set D: dataset folder}; D=${D%/}
TRUTH=${TRUTH:?set TRUTH: full-depth prefix (…cnts.parquet)}
E=${E:-${D}/evaluation}; E=${E%/}
OUT=${OUT:-${E}/icc_shared}
B=${BASELINES:-${D}/baselines}
if [ -z "${MASK:-}" ]; then
    for m in "${D}/run/mask-small-locs_hs.png" "${D}/preprocess/mask-small-locs_hs.png"; do [ -f "${m}" ] && { MASK=${m}; break; }; done
fi
MASK=${MASK:?set MASK: no mask under D/run or D/preprocess}
CONFIG=${CONFIG:-${D}/config.sh}; [ -f "${CONFIG}" ] || CONFIG=${ROOT}/../demo/config.sh
_D=${D}; _E=${E}; _B=${B}; _M=${MASK}; _O=${OUT}; _T=${TRUTH}    # the config may set its own names; keep ours
set +u; source "${CONFIG}"; source "${CONDA_SH}"; conda activate "${CONDA_ENV}"; set -u
D=${_D}; E=${_E}; B=${_B}; MASK=${_M}; OUT=${_O}; TRUTH=${_T}
set -a; source "${ROOT}/../core/repro_config.sh"; set +a
export OMP_NUM_THREADS=${P2G_THREADS} OPENBLAS_NUM_THREADS=${P2G_THREADS} MKL_NUM_THREADS=${P2G_THREADS} NUMEXPR_NUM_THREADS=${P2G_THREADS}
cd "${ROOT}"
pred() {  # first existing qc_predict_<enc>/qc/ under run/ or in_sample/
    for r in run in_sample; do [ -d "${D}/${r}/qc_predict_$1/qc/cnts-super" ] && { echo "${D}/${r}/qc_predict_$1/qc/"; return; }; done
    echo "${D}/run/qc_predict_$1/qc/"
}
MODELS=()
for enc in hipt uni virchow2; do MODELS+=(--model "${enc}=pred:$(pred ${enc})"); done
for b in gaussian_8um gaussian_16um gaussian_32um spatialknn_k9 spatialknn_k25 spatialknn_k49 histknn_k10 histknn_k50 histknn_k100 sprod; do
    MODELS+=(--model "${b}=pred:${B}/run_${b}/")
done
MODELS+=(--model "downsampled=observed:${D}/inputs/")
echo "[$(date '+%F %T')] D ${D}, truth ${TRUTH}, mask ${MASK}, labels ${E}/nmi/seed0/labels/original.pickle, out ${OUT}"
for p in original own; do
    python evaluation/icc_shared_labels.py --truth_pref "${TRUTH}" --domain_pref "${D}/inputs/" --mask "${MASK}" \
        --gene_list "${E}/eval-gene-names.txt" --labels "${E}/nmi/seed0/labels/original.pickle" --pca "${p}" \
        "${MODELS[@]}" --out "${OUT}/"
done
echo "[$(date '+%F %T')] done: ${OUT}/icc_shared_labels_{original,own}.tsv"
