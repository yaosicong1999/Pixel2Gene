#!/bin/bash
# Stripe ablation analysis of one dataset (letter R2#3 / R3#7): residual stripe and accuracy against the pre-stripe truth.
#   D=CRC-P2 [ARMS="filter_p70 random_matched_p70"] [P_I_ORDER=<revision 1 striped cnts.parquet>] bash ablation/qc_xenium_stripe/run_stripe_analysis.sh
# Reads  data_revision2/ablation/qc_xenium_stripe/<D>/{<arm>/preprocess,<arm>/in_sample,extras/hard_stripe_p_i.pickle}
#        and the truth data_revision2/xenium/<D>/inputs/.
# Writes data_revision2/ablation/qc_xenium_stripe/<D>/results/{bandcontrast,accuracy}/ (bandcontrast: residual stripe,
#        stripe_bandcontrast.py; accuracy: Pearson/Spearman/cosine/RMSE per gene, evaluation/run_evaluation.sh).
# Run on a CPU node, e.g. bsub -q mingyao_normal -n 8 -R "rusage[mem=64000]" -M 64000 -o <log> "D=CRC-P2 bash ...".
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
R2=/project/pixel2gene/data_revision2
D=${D:?set D (CRC-P2 or HLC)}
ARMS=${ARMS:-filter_p70 random_matched_p70}
A=${R2}/ablation/qc_xenium_stripe/${D}
TRUTH=${R2}/xenium/${D}/inputs/
case ${D} in
    CRC-P2) P_I_ORDER=${P_I_ORDER:-/project/pixel2gene/data_revision/Xenium-CRC-P2-stripe/cnts.parquet} ;;
    *) P_I_ORDER=${P_I_ORDER:?set P_I_ORDER: the parquet whose row order matches extras/hard_stripe_p_i.pickle} ;;
esac
first=${ARMS%% *}
runs=(); dirs=()
for arm in ${ARMS}; do
    q=$(ls -d ${A}/${arm}/in_sample/qc_predict_*/qc/ | head -1)
    [ -d "${q}cnts-super" ] || { echo "[ERROR] ${arm}: no ${q}cnts-super (predict not finished?)" >&2; exit 1; }
    runs+=(--run "${arm}=${q}"); dirs+=("${A}/${arm}/in_sample/")
done
echo "[$(date '+%F %T')] ${D}: residual stripe of ${ARMS}"
python "${ROOT}/ablation/qc_xenium_stripe/stripe_bandcontrast.py" --input_pref ${A}/${first}/preprocess/ --truth_pref ${TRUTH} \
    --mask ${A}/${first}/preprocess/mask-small-locs_hs.png --p_i ${A}/extras/hard_stripe_p_i.pickle --p_i_order ${P_I_ORDER} \
    "${runs[@]}" --n_top 50 --out ${A}/results/bandcontrast/
echo "[$(date '+%F %T')] ${D}: accuracy against the pre-stripe truth"
CONFIG=${A}/${first}/config.sh PREP=${A}/${first}/preprocess/ TRUTH_DIR=${TRUTH} OUT=${A}/results/accuracy/ \
    RUNS="${dirs[*]} downsampled" NAMES="${ARMS} observed_striped" WORKERS=${WORKERS:-8} bash "${ROOT}/evaluation/run_evaluation.sh"
echo "[$(date '+%F %T')] done: ${A}/results/"
