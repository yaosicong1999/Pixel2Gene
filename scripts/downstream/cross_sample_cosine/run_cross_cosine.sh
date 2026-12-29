#!/bin/bash
# Cross-sample / cross-section gene-level cosine similarity (letter R2#6, Fig. R2-10 / R3-7, Supp. Fig. 24), on this node (CPU).
#   bash downstream/cross_sample_cosine/run_cross_cosine.sh            [ONLY="<label> ..."]
# For each target: the prediction folder is scored against the target's own observed data (evaluation/run_evaluation.sh,
# truth = <target>/inputs/), on the top N genes by total observed counts of the target (revision 1: 300 Visium HD,
# 20 standard Xenium, 50 Xenium 5K). The letter's number is the median over genes of Cosine_truthpos (superpixels with
# observed count > 0; the revision 1 default, revision_claude_comparison_metrics.py without --all_spots).
# Writes data_revision2/downstream/cross_sample_cosine/<label>/ (run_evaluation output) and summary.tsv beside them.
# Submit: bsub -q mingyao_normal -n 8 -R "rusage[mem=96000]" -M 96000 -o <log> "bash ..."
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
R2=/project/pixel2gene/data_revision2
OUTR=${R2}/downstream/cross_sample_cosine
# label  target  prediction folder (relative to target)  N genes  revision 1 median (letter)
TARGETS="
VHD_CRC-P1      visiumhd/CRC-P1        cross_sample/from_visiumhd-CRC-P2  300  0.80
VHD_CRC-P5      visiumhd/CRC-P5        cross_sample/from_visiumhd-CRC-P2  300  0.76
Xenium_BRCA-S2  xenium/BRCA-S2         cross_sample/from_xenium-BRCA-S1R1 20   0.78
LUAD_P17        xenium/LUAD_P17_full   cross_sample/from_LUAD_P11         50   0.77
LUAD_P19        xenium/LUAD_P19_full   cross_sample/from_LUAD_P11         50   0.75
LUAD_P21        xenium/LUAD_P21_full   cross_sample/from_LUAD_P11         50   0.71
LUAD_P24        xenium/LUAD_P24_full   cross_sample/from_LUAD_P11         50   0.75
Xenium_BRCA-S1R1_insample xenium/BRCA-S1R1 in_sample                  20   0.85
Xenium_BRCA-S1R2 xenium/BRCA-S1R2      cross_sample/from_xenium-BRCA-S1R1 20   NA
Xenium_CRC-P1   xenium/CRC-P1          cross_sample/from_xenium-CRC-P2    20   NA
Xenium_CRC-P5   xenium/CRC-P5          cross_sample/from_xenium-CRC-P2    20   NA
"
ONLY=${ONLY:-}
mkdir -p ${OUTR}
echo "${TARGETS}" | while read -r label tgt run n r1; do
    [ -n "${label}" ] || continue
    if [ -n "${ONLY}" ] && [[ " ${ONLY} " != *" ${label} "* ]]; then continue; fi
    T=${R2}/${tgt}
    if ! ls -d ${T}/${run}/qc_predict_*/qc/cnts-super >/dev/null 2>&1; then echo "[WARN] ${label}: no prediction in ${T}/${run}, skipped" >&2; continue; fi
    echo "[$(date '+%F %T')] ${label}: ${tgt}/${run}, top ${n} genes"
    CFG=${T}/config.sh; TDIR=${T}/inputs/
    if [ ! -e ${T}/inputs/locs.tsv ] && [ ! -e ${T}/inputs/locs.parquet ]; then
        # raw-scale inputs (locs-raw.tsv only, e.g. BRCA-S2, BRCA-S1R2): use the rescaled copies in preprocess/
        mkdir -p ${OUTR}/${label}; CFG=${OUTR}/${label}/config.sh; TDIR=${T}/preprocess/
        printf 'source "%s"\nINPUT=%s\n' "${T}/config.sh" "${T}/preprocess/" > ${CFG}
        echo "  inputs/ has no locs.tsv: INPUT and truth from ${T}/preprocess/"
    fi
    CONFIG=${CFG} PREP=${T}/preprocess/ TRUTH_DIR=${TDIR} OUT=${OUTR}/${label}/ RUNS="${T}/${run}/" \
        NAMES=Pixel2Gene N_EVAL_HEG=${n} N_EVAL_HVG=0 NMI=0 WORKERS=${WORKERS:-8} bash "${ROOT}/evaluation/run_evaluation.sh" \
        || echo "[WARN] ${label}: evaluation failed" >&2
done
python - "${OUTR}" "${TARGETS}" <<'PY'
import sys, os, pandas as pd
outr, targets = sys.argv[1], sys.argv[2]
rows = []
for line in targets.strip().splitlines():
    label, tgt, run, n, r1 = line.split()
    f = f'{outr}/{label}/per_gene_Pixel2Gene.tsv'
    if not os.path.exists(f):
        rows.append({'label': label, 'target': tgt, 'n_genes': 0}); continue
    d = pd.read_csv(f, sep='\t')
    rows.append({'label': label, 'target': tgt, 'n_genes': len(d),
                 'cosine_truthpos_median': round(d['Cosine_truthpos'].median(), 3),
                 'cosine_all_median': round(d['Cosine_all'].median(), 3),
                 'revision1_median': r1})
s = pd.DataFrame(rows)
s.to_csv(f'{outr}/summary.tsv', sep='\t', index=False)
print(s.to_string(index=False))
PY
