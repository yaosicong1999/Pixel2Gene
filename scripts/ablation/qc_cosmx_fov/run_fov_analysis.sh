#!/bin/bash
# CosMx FOV ablation analysis (letter R2#3, Fig. R2-7; Supp. Fig. 28): residual FOV artefact and accuracy against the
# original (pre-downsampling) HK3039 counts. Revision 1 showed this only qualitatively (glomeruli in affected vs
# unaffected FOVs); here it is measured as in the stripe ablation, with the FOVs playing the role of the bands:
#   unaffected spots (p = 1) vs spots of the downsampled FOVs (p = 0; extras/downsampled_spots.txt)
#   contrast = (mean_unaffected - mean_affected) / (mean_unaffected + mean_affected), per gene, for each arm's
#   prediction, the truth and the downsampled input; residual = contrast / contrast_observed and
#   residual_excess = (contrast - contrast_truth) / (contrast_observed - contrast_truth) (stripe_bandcontrast.py).
#   [ARMS="filter_p70 random_matched_p70"] bash ablation/qc_cosmx_fov/run_fov_analysis.sh
# Reads  data_revision2/ablation/qc_cosmx_fov/HK3039/{<arm>/,extras/downsampled_spots.txt}, truth cosmx/HK3039/inputs/.
# Writes data_revision2/ablation/qc_cosmx_fov/HK3039/{extras/fov_p_i.pickle,results/{fovcontrast,accuracy}/}.
# Run on a CPU node: bsub -q mingyao_normal -n 8 -R "rusage[mem=64000]" -M 64000 -o <log> "bash ...".
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
R2=/project/pixel2gene/data_revision2
ARMS=${ARMS:-filter_p70 random_matched_p70}
A=${R2}/ablation/qc_cosmx_fov/HK3039
TRUTH=${R2}/cosmx/HK3039/inputs/
first=${ARMS%% *}
ORDER=${A}/${first}/inputs/cnts.parquet
python - "${ORDER}" "${A}/extras/downsampled_spots.txt" "${A}/extras/fov_p_i.pickle" <<'PY'
import pickle, sys
import numpy as np, pandas as pd
order, spots, out = sys.argv[1:]
idx = pd.read_parquet(order, columns=[]).index.astype(str)
down = {l.strip() for l in open(spots) if l.strip()}
hit = idx.isin(down)
if hit.sum() != len(down):
    sys.exit(f'{len(down)} downsampled spots listed, {hit.sum()} of them found in {order} (ids differ?)')
pickle.dump(np.where(hit, 0.0, 1.0), open(out, 'wb'))
print(f'{out}: {hit.sum()} spots in downsampled FOVs (p = 0), {(~hit).sum()} others (p = 1)')
PY
runs=(); dirs=()
for arm in ${ARMS}; do
    q=$(ls -d ${A}/${arm}/in_sample/qc_predict_*/qc/ | head -1)
    [ -d "${q}cnts-super" ] || { echo "[ERROR] ${arm}: no ${q}cnts-super" >&2; exit 1; }
    runs+=(--run "${arm}=${q}"); dirs+=("${A}/${arm}/in_sample/")
done
echo "[$(date '+%F %T')] HK3039: residual FOV artefact of ${ARMS}"
python "${ROOT}/ablation/qc_xenium_stripe/stripe_bandcontrast.py" --input_pref ${A}/${first}/preprocess/ --truth_pref ${TRUTH} \
    --mask ${A}/${first}/preprocess/mask-small-locs_hs.png --p_i ${A}/extras/fov_p_i.pickle --p_i_order ${ORDER} \
    "${runs[@]}" --n_top 50 --out ${A}/results/fovcontrast/
echo "[$(date '+%F %T')] HK3039: accuracy against the original counts"
CONFIG=${A}/${first}/config.sh PREP=${A}/${first}/preprocess/ TRUTH_DIR=${TRUTH} OUT=${A}/results/accuracy/ \
    RUNS="${dirs[*]} downsampled" NAMES="${ARMS} observed_fov_downsampled" WORKERS=${WORKERS:-8} bash "${ROOT}/evaluation/run_evaluation.sh"
echo "[$(date '+%F %T')] done: ${A}/results/"
