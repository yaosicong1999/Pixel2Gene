#!/bin/bash
# baselines/run_baselines.sh: the evaluation baselines of one dataset, on this node (CPU), one output folder per
# method and setting (baselines/README.md).
#   CONFIG=<config> PREP=<preprocessed folder> bash paper/baselines/run_baselines.sh
#   METHODS=gaussian bash paper/baselines/run_baselines.sh
#   METHODS=sprod SPROD_GENES_FILE=<genes.txt> bash paper/baselines/run_baselines.sh     (not in the default METHODS: about a day)
# Needs:    CONFIG as for demo/ (INPUT: the downsampled cnts.parquet and locs.tsv); PREP: a folder where
#           demo/preprocess.sh has finished (locs and tissue masks, HIPT features, gene list).
# Produces: OUT_ROOT/run_gaussian_<8 x sigma>um/, run_spatialknn_k<k>/, run_histknn_k<k>/, run_constant/, each with
#           cnts-super/<gene>.pickle (the per-gene format of Pixel2Gene's combined predictions), predict-gene-names.txt
#           and params.txt. A setting whose folder exists is skipped.
#           sprod: OUT_ROOT/run_sprod/ in the same format; Sprod's own files stay in SPROD_WORK (input/, output/).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
CONFIG=${CONFIG:-${ROOT}/../demo/config.sh}
source "${CONFIG}"
PREP=${PREP:-${S}}                                     # preprocessed folder (default: the config's work folder)
PREP=${PREP%/}/
OUT_ROOT=${OUT_ROOT:-$(dirname "${S%/}")}               # output root (default: the parent folder of S)
OUT_ROOT=${OUT_ROOT%/}/
METHODS=${METHODS:-"gaussian spatialknn histknn constant"}
GAUSSIAN_SIGMAS=${GAUSSIAN_SIGMAS:-"1 2 4"}             # superpixels (1 superpixel = 8 um): 8, 16, 32 um
SPATIALKNN_K=${SPATIALKNN_K:-"9 25 49"}                 # nearest observed bins, self included
HISTKNN_K=${HISTKNN_K:-"10 50 100"}                     # nearest observed bins by z-scored HIPT features (self included)
PRED_GENES_FILE=${PRED_GENES_FILE:-}                   # predicted genes, as for demo/predict.sh: a file (wins), ...
N_PRED_HEG=${N_PRED_HEG:-}                             # ... or the training-gene rule on INPUT with these numbers, ...
N_PRED_HVG=${N_PRED_HVG:-}                             # ... else every training gene (PREP/gene-names.txt)
MAX_PRED_GENES=${MAX_PRED_GENES:-3000}                 # then at most this many, the first by total UMI
GENES=${OUT_ROOT}baselines_genes/genes-to-predict.txt  # the predicted genes (written below)
MASK=${MASK:-${PREP}mask-small-locs.png}                # domain: single-bin superpixels; no tissue mask (input support and output)
SPROD_MASK=${SPROD_MASK:-${PREP}mask-small-locs_hs.png}  # sprod: output domain (unchanged: the tissue mask of its existing maps)
SPROD_GENES_FILE=${SPROD_GENES_FILE:-${GENES}}          # sprod: genes it runs on (default: the genes of the other baselines)
SPROD_EXISTING=${SPROD_EXISTING:-}                      # sprod: folders of existing Sprod maps (<gene>.pickle, same input and mask); their genes are linked, not rerun
SPROD_FEATURES_DIR=${SPROD_FEATURES_DIR:-}              # sprod: folder with spot_level_{intensity,texture}_features.csv of an earlier Sprod run on the same image and spots; linked, so Sprod skips its feature extraction
SPROD_WORK=${SPROD_WORK:-${OUT_ROOT}sprod_work/}        # sprod: its input and output files
SPROD_REPO=${SPROD_REPO:-/project/pixel2gene/SPROD}     # sprod: the repository (commit d3c117c)
SPROD_ENV=${SPROD_ENV:-sprod}                           # sprod: its conda env
set +u; source "${CONDA_SH}"; conda activate "${CONDA_ENV}"; set -u
set -a; source "${ROOT}/../core/repro_config.sh"; set +a
export OMP_NUM_THREADS=${P2G_THREADS} OPENBLAS_NUM_THREADS=${P2G_THREADS} MKL_NUM_THREADS=${P2G_THREADS} NUMEXPR_NUM_THREADS=${P2G_THREADS}
export PYTHONHASHSEED MPLBACKEND=Agg
cd "${ROOT}/baselines"
mkdir -p "${OUT_ROOT}"
echo "[$(date '+%F %T')] baselines of ${DATASET}: INPUT ${INPUT}, PREP ${PREP}, OUT_ROOT ${OUT_ROOT}, methods: ${METHODS}"
mkdir -p "${OUT_ROOT}baselines_genes"
REQ=()
if [ -n "${PRED_GENES_FILE}" ]; then
    REQ=(--requested "${PRED_GENES_FILE}")
elif [ -n "${N_PRED_HEG}${N_PRED_HVG}" ]; then
    sel="${OUT_ROOT}baselines_genes/selection/gene-names-heg${N_PRED_HEG:-0}-hvg${N_PRED_HVG:-0}.txt"
    if [ ! -f "${sel}" ]; then
        mkdir -p "${OUT_ROOT}baselines_genes/selection"
        python "${ROOT}/../core/preprocess_select_genes.py" "${INPUT}" --n_heg "${N_PRED_HEG:-0}" --n_hvg "${N_PRED_HVG:-0}" --out "${sel}"
    fi
    REQ=(--requested "${sel}")
fi
python "${ROOT}/../core/select_gene_set.py" --above "${PREP}gene-names.txt" "${REQ[@]}" --max_genes "${MAX_PRED_GENES}" --label "predicted genes" --out "${GENES}"

for m in ${METHODS}; do
    todo=""
    case "${m}" in
        gaussian)
            for s in ${GAUSSIAN_SIGMAS}; do
                d="${OUT_ROOT}run_gaussian_$(awk -v s="${s}" 'BEGIN {printf "%g", 8 * s}')um"
                if [ -d "${d}" ]; then echo "[$(date '+%F %T')] gaussian sigma ${s}: skip (${d} exists)"; else echo "[$(date '+%F %T')] gaussian sigma ${s} -> ${d}"; todo="${todo} ${s}"; fi
            done
            if [ -n "${todo}" ]; then python spatial.py --pref "${INPUT}" --mask "${MASK}" --genes "${GENES}" --out_root "${OUT_ROOT}" --gaussian ${todo} --device cpu; fi
            ;;
        spatialknn)
            for k in ${SPATIALKNN_K}; do
                d="${OUT_ROOT}run_spatialknn_k${k}"
                if [ -d "${d}" ]; then echo "[$(date '+%F %T')] spatial kNN k ${k}: skip (${d} exists)"; else echo "[$(date '+%F %T')] spatial kNN k ${k} -> ${d}"; todo="${todo} ${k}"; fi
            done
            if [ -n "${todo}" ]; then python spatial.py --pref "${INPUT}" --mask "${MASK}" --genes "${GENES}" --out_root "${OUT_ROOT}" --knn ${todo} --device cpu; fi
            ;;
        histknn)
            for k in ${HISTKNN_K}; do
                d="${OUT_ROOT}run_histknn_k${k}"
                if [ -d "${d}" ]; then echo "[$(date '+%F %T')] histology kNN k ${k}: skip (${d} exists)"; else echo "[$(date '+%F %T')] histology kNN k ${k} -> ${d}"; todo="${todo} ${k}"; fi
            done
            if [ -n "${todo}" ]; then python histology_knn.py --prep "${PREP}" --features zscore --mask "${MASK}" --genes "${GENES}" --out_root "${OUT_ROOT}" --k ${todo} --device cpu; fi
            ;;
        constant)
            d="${OUT_ROOT}run_constant"
            if [ -d "${d}" ]; then echo "[$(date '+%F %T')] constant: skip (${d} exists)"
            else
                echo "[$(date '+%F %T')] constant -> ${d}"
                python spatial.py --pref "${INPUT}" --mask "${MASK}" --genes "${GENES}" --out_root "${OUT_ROOT}" --constant --device cpu
            fi
            ;;
        sprod)
            # Sprod as run for the benchmark (tag r2-crcp2d-benchmark): batch mode, every
            # other argument default (radius 0.08 x the section width), numpy seed 0, one BLAS thread, Pool(16).
            d="${OUT_ROOT}run_sprod"
            if [ -d "${d}" ]; then echo "[$(date '+%F %T')] sprod: skip (${d} exists)"
            else
                W="${SPROD_WORK%/}/"
                echo "[$(date '+%F %T')] sprod, genes ${SPROD_GENES_FILE} -> ${d} (work folder ${W})"
                mkdir -p "${W}"
                python sprod_run.py prepare --pref "${INPUT}" --genes "${SPROD_GENES_FILE}" --mask "${SPROD_MASK}" --out "${W}input" --existing ${SPROD_EXISTING}
                if [ -s "${W}input/genes_run.txt" ] && [ ! -f "${W}output/denoised_stitched.txt" ]; then
                    if [ -n "${SPROD_FEATURES_DIR}" ]; then
                        ln -sf "${SPROD_FEATURES_DIR%/}/spot_level_intensity_features.csv" "${SPROD_FEATURES_DIR%/}/spot_level_texture_features.csv" "${W}input/"
                    fi
                    echo "[$(date '+%F %T')] sprod.py on $(wc -l < "${W}input/genes_run.txt") genes (log: ${W}output/sprod_log.txt)"
                    (
                        set +u; conda activate "${SPROD_ENV}"; set -u
                        export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
                        unset PYTHONPATH
                        cd "${W}"
                        python -c "import sys, runpy, numpy as np; np.random.seed(0); sys.argv = ['sprod.py', '${W}input', '${W}output', '-y', 'batch']; runpy.run_path('${SPROD_REPO}/sprod.py', run_name='__main__')"
                    )
                fi
                python sprod_run.py convert --pref "${INPUT}" --genes "${SPROD_GENES_FILE}" --mask "${SPROD_MASK}" --run "${W}" --out_root "${OUT_ROOT}" --existing ${SPROD_EXISTING}
            fi
            ;;
        *) echo "unknown method ${m} (gaussian spatialknn histknn constant sprod)" >&2; exit 2;;
    esac
done
echo "[$(date '+%F %T')] baselines done"
