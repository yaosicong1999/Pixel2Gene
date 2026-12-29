#!/bin/bash
# Cross-sample predictions vs a constant map, a histology-cluster predictor and the in-sample reference
# (letter R1 #3, R3 #12/13; Supp. Fig. 24). One LSF job per pair (pairs.tsv), then one summary job.
#   conda activate pixel2gene_r2_openblas
#   bash downstream/cross_sample_cosine/run_cross_baselines.sh                 [ONLY="<label> ..."] [TEST=20]
# TEST=N scores only the first N genes into ${OUT}_test/ (a quick end-to-end check).
# Output: data_revision2/downstream/cross_sample_cosine/baselines/{pairs/<label>/,summary.tsv,check.tsv,scope.tsv}
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
R2=/project/pixel2gene/data_revision2
OUT=${R2}/downstream/cross_sample_cosine/baselines
TEST=${TEST:-0}
[ "${TEST}" -gt 0 ] && OUT=${OUT}_test
ONLY=${ONLY:-}
mkdir -p ${OUT}/logs
deps=()
while read -r label target run source platform; do
    [[ -z "${label}" || "${label}" == \#* ]] && continue
    if [ -n "${ONLY}" ] && [[ " ${ONLY} " != *" ${label} "* ]]; then continue; fi
    case ${platform} in Xenium5K|VisiumHD) mem=192000 ;; *) mem=64000 ;; esac
    [ "${TEST}" -gt 0 ] && mem=64000
    id=$(bsub -q mingyao_normal -n 8 -R "rusage[mem=${mem}] span[hosts=1]" -M ${mem} -J xsb_${label} \
        -o ${OUT}/logs/${label}.log \
        "python ${HERE}/cross_sample_eval.py score ${label} --out ${OUT} --workers 8 --max_genes ${TEST}" \
        | sed -n 's/.*<\([0-9]*\)>.*/\1/p')
    echo "${label}: job ${id}"
    deps+=("done(${id})")
done < ${HERE}/pairs.tsv
# the summary waits for every pair; if one fails, fix it, rerun it with ONLY=, or run the summarize line by hand
dep=$(printf ' && %s' "${deps[@]}"); dep=${dep# && }
bsub -q mingyao_normal -n 1 -M 16000 -w "${dep}" -J xsb_summary -o ${OUT}/logs/summary.log \
    "python ${HERE}/cross_sample_eval.py summarize --out ${OUT}" | sed 's/^/summary: /'
