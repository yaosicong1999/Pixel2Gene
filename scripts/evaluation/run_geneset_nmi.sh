#!/bin/bash
# evaluation/run_geneset_nmi.sh: clustering agreement of one gene set (R3 #7/8, part a) with evaluation/cluster_nmi.py, the
# settings of the main evaluation (evaluation/run_evaluation.sh, NMI=1): truth inputs_original/, domain inputs/, mask
# run/mask-small-locs_hs.png, k = 15, MiniBatchKMeans seeds 0-4. Each model is a separate cluster_nmi.py call (same
# computation; rows accumulate in fig2c_nmi_icc.tsv), so a model whose clustering stops (cluster_nmi.py requires exactly
# 15 clusters) does not stop the others; failures are listed in <OUT>/failed.txt.
#   REF=same: seed 0 clusters the original data on the set (reference); seeds 1-4 keep that reference fixed.
#   REF=all:  every seed uses the fixed reference <G>/ALL/ref_same/seed0/labels/original.pickle (original data, all genes).
# usage: DATASET=<dataset folder> TRUTH=<inputs_original/ prefix> SET=H|HM|ALL REF=same|all bash evaluation/run_geneset_nmi.sh
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
B=${DATASET%/}; G=${B}/evaluation_genesets
OUT=${G}/${SET}/ref_${REF}
GENES=${G}/${SET}/genes.txt
cd "${ROOT}"
COMMON=(--truth_pref "${TRUTH}" --domain_pref "${B}/inputs/" --mask "${B}/run/mask-small-locs_hs.png" --gene_list "${GENES}")
MODELS=("run_hipt=pred:${B}/run/qc_predict_hipt/qc/" "run_gaussian_8um=pred:${B}/run_gaussian_8um/"
        "run_gaussian_16um=pred:${B}/run_gaussian_16um/" "downsampled=observed:${B}/inputs/")
mkdir -p "${OUT}"
: > "${OUT}/failed.txt"
for s in 0 1 2 3 4; do
    if [ "${REF}" = same ]; then
        REFLAB=${OUT}/seed0/labels/original.pickle
        if [ "${s}" = 0 ]; then SEEDARG=(); else SEEDARG=(--mbkm_seed "${s}" --reference_labels "${REFLAB}"); fi
        if [ "${s}" != 0 ] && [ ! -f "${REFLAB}" ]; then echo "seed ${s}: no reference (${REFLAB})" | tee -a "${OUT}/failed.txt"; continue; fi
    else
        SEEDARG=(--mbkm_seed "${s}" --reference_labels "${G}/ALL/ref_same/seed0/labels/original.pickle")
    fi
    for m in "${MODELS[@]}"; do
        echo "[$(date '+%F %T')] ${SET} ref_${REF} seed ${s} ${m%%=*}"
        if ! python evaluation/cluster_nmi.py "${COMMON[@]}" --out "${OUT}/seed${s}/" "${SEEDARG[@]}" --model "${m}"; then
            echo "seed ${s} ${m%%=*}: cluster_nmi.py failed (see the log)" | tee -a "${OUT}/failed.txt"
        fi
    done
done
echo "[$(date '+%F %T')] done; failures:"; cat "${OUT}/failed.txt"
