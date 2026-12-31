#!/bin/bash
# evaluation/run_evaluation.sh: score prediction folders on this node (CPU); with or without a truth
# (evaluation/README.md).
#   CONFIG=<config> PREP=<preprocessed folder> RUNS="<folder> ... downsampled" [TRUTH_DIR=<folder>] bash paper/evaluation/run_evaluation.sh
# RUNS: folders holding cnts-super/<gene>.pickle (baselines/ run_* folders), Pixel2Gene work folders (their
#       qc_predict_*/qc/ is scored), or "downsampled" (the config's INPUT counts). NAMES: optional labels, same order
#       (default: the folder names).
# Genes: EVAL_GENES_FILE, else the training-gene rule on the INPUT counts with N_EVAL_HEG / N_EVAL_HVG (top by total
#       UMI + top by variance; core/preprocess_select_genes.py), else every predicted gene; then only the genes
#       predicted by every run. The list used is OUT/eval-gene-names.txt.
# Domain: superpixels of PREP's tissue mask holding exactly one INPUT bin; with a truth, only those where the truth
#       is defined too, so every metric uses the same superpixels.
# Always: Moran's I at 8 um per gene and run (descriptive). With TRUTH_DIR (the full-depth cnts.parquet and locs):
#       Pearson, Spearman, cosine (truth > 0, and all bins), RMSE, MAE, the paired comparisons against REFERENCE
#       (default: the first run), and with NMI=1 the Fig. 2c clustering NMI over 5 seeds.
# Produces in OUT: eval-gene-names.txt, per_gene_<name>.tsv per run, summary.tsv, and with a truth per_gene_original.tsv,
#       paired.tsv, nmi/. A run whose per_gene file exists is skipped.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
CONFIG=${CONFIG:-${ROOT}/../demo/config.sh}
source "${CONFIG}"
PREP=${PREP:-${S}}                                       # preprocessed folder: the tissue mask
PREP=${PREP%/}/
MASK=${MASK:-${PREP}mask-small-locs_hs.png}
OUT=${OUT:-$(dirname "${S%/}")/evaluation}               # output folder (default: <parent of S>/evaluation/)
OUT=${OUT%/}/
RUNS=${RUNS:?set RUNS: the prediction folders to score (and/or downsampled)}
NAMES=${NAMES:-}
TRUTH_DIR=${TRUTH_DIR:-}                                 # folder of the full-depth data; empty: truth-free metrics only
EVAL_GENES_FILE=${EVAL_GENES_FILE:-}                     # evaluation genes from a file (wins over the numbers)
N_EVAL_HEG=${N_EVAL_HEG:-}                               # or: top N by total UMI of the input counts ...
N_EVAL_HVG=${N_EVAL_HVG:-}                               # ... plus top N by variance; all empty: every predicted gene
NMI=${NMI:-0}                                            # 1 (and a truth): NMI, Fig. 2c clustering, k = 15, 5 seeds
WORKERS=${WORKERS:-8}
set +u; source "${CONDA_SH}"; conda activate "${CONDA_ENV}"; set -u
set -a; source "${ROOT}/../core/repro_config.sh"; set +a
export OMP_NUM_THREADS=${P2G_THREADS} OPENBLAS_NUM_THREADS=${P2G_THREADS} MKL_NUM_THREADS=${P2G_THREADS} NUMEXPR_NUM_THREADS=${P2G_THREADS}
export PYTHONHASHSEED MPLBACKEND=Agg
cd "${ROOT}"
mkdir -p "${OUT}"
TRUTH=""                                                 # truth prefix: <TRUTH_DIR>/ or <TRUTH_DIR>/<name>- (…cnts.parquet)
if [ -n "${TRUTH_DIR}" ]; then
    TRUTH_DIR=${TRUTH_DIR%/}/
    if [ -f "${TRUTH_DIR}cnts.parquet" ]; then TRUTH=${TRUTH_DIR}; else f=$(ls "${TRUTH_DIR}"*cnts.parquet | head -1); TRUTH=${f%cnts.parquet}; fi
fi
echo "[$(date '+%F %T')] evaluation of ${DATASET}: input ${INPUT}, truth ${TRUTH:-none}, mask ${MASK}, out ${OUT}"

names=(); models=(); folders=(); i=0
read -r -a labels <<< "${NAMES}"
for r in ${RUNS}; do
    if [ "${r}" = downsampled ]; then
        name=downsampled; spec="observed:${INPUT}"
    else
        r=${r%/}/
        if [ -d "${r}cnts-super" ]; then folder=${r}; else folder=$(ls -d "${r}"qc_predict_*/qc/ | head -1); fi
        name=$(basename "${r%/}"); spec="pred:${folder}"; folders+=("${folder}")
    fi
    name=${labels[$i]:-${name}}; i=$((i + 1))
    names+=("${name}"); models+=(--model "${name}=${spec}")
done

REQ=()
if [ -n "${EVAL_GENES_FILE}" ]; then
    echo "[$(date '+%F %T')] evaluation genes requested: ${EVAL_GENES_FILE}"
    REQ=(--requested "${EVAL_GENES_FILE}")
elif [ -n "${N_EVAL_HEG}${N_EVAL_HVG}" ]; then
    echo "[$(date '+%F %T')] evaluation genes requested: top ${N_EVAL_HEG:-0} by total UMI + top ${N_EVAL_HVG:-0} by variance of the input counts"
    mkdir -p "${OUT}selection"
    if [ ! -f "${OUT}selection/gene-names.txt" ]; then
        (cd ../core && python preprocess_select_genes.py "${INPUT}" --n_heg "${N_EVAL_HEG:-0}" --n_hvg "${N_EVAL_HVG:-0}" --out "${OUT}selection/gene-names.txt")
    fi
    REQ=(--requested "${OUT}selection/gene-names.txt")
fi
python evaluation/eval_genes.py "${REQ[@]}" --runs "${folders[@]}" --out "${OUT}eval-gene-names.txt"
GENES=${OUT}eval-gene-names.txt

todo=()
for name in "${names[@]}"; do
    if [ -f "${OUT}per_gene_${name}.tsv" ]; then echo "[$(date '+%F %T')] ${name}: skip (${OUT}per_gene_${name}.tsv exists)"
    else echo "[$(date '+%F %T')] ${name}: to score"; todo+=("${name}"); fi
done
TR=()
if [ -n "${TRUTH}" ]; then
    TR=(--truth_pref "${TRUTH}")
    [ -f "${OUT}per_gene_original.tsv" ] || todo+=(original)
fi
if [ ${#todo[@]} -gt 0 ]; then
    echo "[$(date '+%F %T')] per-gene scores of: ${todo[*]}"
    python evaluation/score_per_gene.py --input_pref "${INPUT}" "${TR[@]}" --mask "${MASK}" --genes "${GENES}" --out "${OUT}" "${models[@]}" --only "${todo[@]}" --workers "${WORKERS}"
fi

NMIDIR=()
if [ "${NMI}" = 1 ] && [ -n "${TRUTH}" ]; then
    cl=(); for j in "${!names[@]}"; do case "${names[$j]}" in *constant*) ;; *) cl+=("${models[$((2 * j))]}" "${models[$((2 * j + 1))]}");; esac; done
    for s in 0 1 2 3 4; do
        echo "[$(date '+%F %T')] NMI, MiniBatchKMeans seed ${s} -> ${OUT}nmi/seed${s}/"
        if [ "${s}" = 0 ]; then
            python evaluation/cluster_nmi.py --truth_pref "${TRUTH}" --domain_pref "${INPUT}" --mask "${MASK}" --gene_list "${GENES}" --out "${OUT}nmi/seed0/" "${cl[@]}"
        else
            python evaluation/cluster_nmi.py --truth_pref "${TRUTH}" --domain_pref "${INPUT}" --mask "${MASK}" --gene_list "${GENES}" --out "${OUT}nmi/seed${s}/" --mbkm_seed "${s}" --reference_labels "${OUT}nmi/seed0/labels/original.pickle" "${cl[@]}"
        fi
    done
    NMIDIR=(--nmi_dir "${OUT}nmi")
fi

echo "[$(date '+%F %T')] summary.tsv$([ -n "${TRUTH}" ] && echo " and paired.tsv (reference ${REFERENCE:-${names[0]}})")"
python evaluation/summarize.py --out "${OUT}" --genes "${GENES}" --names "${names[@]}" --reference "${REFERENCE:-${names[0]}}" "${NMIDIR[@]}"
echo "[$(date '+%F %T')] evaluation done: ${OUT}summary.tsv"
