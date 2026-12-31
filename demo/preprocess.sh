#!/bin/bash
# demo/preprocess.sh: preprocessing of one dataset on this GPU node (arm A's steps), one command per step.
#   [CONFIG=demo/config.sh] bash demo/preprocess.sh
#   ONLY_FEATURES=1 ENCODER=uni bash demo/preprocess.sh   # add one encoder's features to an existing S, nothing else
#   FEATURES_FROM_INPUT=1 (config): take embeddings-<encoder>.pickle from INPUT instead of extracting (binning ablation)
# Needs:    INPUT with cnts.parquet and, for each of image, spots and radius, either the file at 0.5 um/px or its raw
#           version (as core/run_preprocessing.sh of the original pipeline):
#             he.jpg     or he-raw.jpg   + pixel-size-raw.txt  (rescaled to 0.5 um/px, padded to a multiple of 256)
#             locs.tsv   or locs-raw.tsv + pixel-size-raw.txt  (rescaled)
#             radius.txt or radius-raw.txt + pixel-size-raw.txt (rescaled, rounded)
#           pixel-size-raw.txt: um per pixel of the raw image. A file at 0.5 um/px wins over its raw version.
# Produces: in S: input copies, mask-small-{hs,locs,locs_hs,qc}.png, embeddings-hipt.pickle (+ -<ENCODER>), umi*.pickle,
#           qc_clusters/, gene-names*.txt, mask-small-qc_{train,test}_fold_<k>.png; logs in LOGDIR.
set -euo pipefail
CONFIG=${CONFIG:-$(cd "$(dirname "$0")" && pwd)/config.sh}
source "${CONFIG}"
CORE=$(cd "$(dirname "$0")/../core" && pwd)
set +u; source "${CONDA_SH}"; conda activate "${CONDA_ENV}"; set -u
set -a; source "${CORE}/repro_config.sh"; set +a
export OMP_NUM_THREADS=${P2G_THREADS} OPENBLAS_NUM_THREADS=${P2G_THREADS} MKL_NUM_THREADS=${P2G_THREADS} NUMEXPR_NUM_THREADS=${P2G_THREADS}
export PYTHONHASHSEED CUBLAS_WORKSPACE_CONFIG MPLBACKEND=Agg
cd "${CORE}"
mkdir -p "${S}" "${LOGDIR}"

if [ "${ONLY_FEATURES:-0}" = 1 ]; then
    echo "[$(date '+%F %T')] ONLY_FEATURES=1: ${ENCODER} features into ${S}; every other step skipped"
    if [ "${ENCODER}" = hipt ]; then
        python extract_features.py --encoder hipt --prefix "${S}" --device cuda --seed 0
    else
        python extract_features.py --encoder "${ENCODER}" --prefix "${S}" --device cuda
    fi
    exit 0
fi

echo "[$(date '+%F %T')] copy the inputs into ${S}"
if [ "${INPUT}" != "${S}" ]; then
    for f in cnts.parquet he.jpg he-raw.jpg locs.tsv locs-raw.tsv radius.txt radius-raw.txt pixel-size-raw.txt; do
        if [ -f "${INPUT}${f}" ]; then cp -p "${INPUT}${f}" "${S}${f}"; fi
    done
fi

# raw inputs: rescale to 0.5 um/px (rescale.py), pad the image to a multiple of 256 px (preprocess.py)
need_raw() {   # $1: the file at 0.5 um/px that is missing; $2: its raw version
    for f in "$2" pixel-size-raw.txt; do
        if [ ! -f "${S}${f}" ]; then
            echo "[ERROR] no ${INPUT}$1, and no ${INPUT}${f} to make it from" >&2; exit 1
        fi
    done
    echo 0.5 > "${S}pixel-size.txt"   # the target resolution of rescale.py
}
if [ ! -f "${S}he.jpg" ]; then
    need_raw he.jpg he-raw.jpg
    echo "[$(date '+%F %T')] raw image: he-raw.jpg -> he-scaled.jpg (0.5 um/px) -> he.jpg (padded)"
    python rescale.py "${S}" --image
    python preprocess.py "${S}" --image
fi
if [ ! -f "${S}locs.tsv" ]; then
    need_raw locs.tsv locs-raw.tsv
    echo "[$(date '+%F %T')] raw spots: locs-raw.tsv -> locs.tsv"
    python rescale.py "${S}" --locs
fi
if [ ! -f "${S}radius.txt" ]; then
    need_raw radius.txt radius-raw.txt
    echo "[$(date '+%F %T')] raw radius: radius-raw.txt -> radius.txt"
    python rescale.py "${S}" --radius
fi
echo "[$(date '+%F %T')] check the inputs at 0.5 um/px"
python ../tools/check_run_inputs.py "${S}"

echo "[$(date '+%F %T')] decoder check: Pillow must decode JPEG with libjpeg-turbo"
python check_pillow_decoder.py --strict

echo "[$(date '+%F %T')] settings and effective threads -> ${LOGDIR}settings.json"
python repro_config.py --json "${LOGDIR}settings.json"

echo "[$(date '+%F %T')] tissue mask: HistoSweep -> mask-small-hs.png"
python preprocess_get_mask_hs.py "${S}" --patch_size 16 --density_thresh 100 --clean_background 1 --min_size 10 --glcm_levels 64 --gmm_seed 45 --gmm_n_init 1

echo "[$(date '+%F %T')] tissue mask: superpixels holding exactly one spot -> mask-small-locs.png"
python preprocess_get_mask_locs.py "${S}"

echo "[$(date '+%F %T')] tissue mask: intersection -> mask-small-locs_hs.png"
python preprocess_get_mask_combined.py "${S}mask-small-hs.png" "${S}mask-small-locs.png" --out "${S}mask-small-locs_hs.png"

if [ "${FEATURES_FROM_INPUT:-0}" = 1 ]; then
    # superpixel-size ablation: the features of the coarse grid are block means of the native ones
    # (ablation/binning/bin_superpixels.py), never extracted again from the downsampled image
    for e in $(echo hipt "${ENCODER}" | tr ' ' '\n' | sort -u); do
        if [ ! -f "${INPUT}embeddings-${e}.pickle" ]; then
            echo "[ERROR] FEATURES_FROM_INPUT=1: no ${INPUT}embeddings-${e}.pickle" >&2; exit 1
        fi
        echo "[$(date '+%F %T')] FEATURES_FROM_INPUT=1: ${INPUT}embeddings-${e}.pickle -> ${S} (no extraction)"
        cp -p "${INPUT}embeddings-${e}.pickle" "${S}embeddings-${e}.pickle"
    done
else
echo "[$(date '+%F %T')] HIPT features (GPU) -> embeddings-hipt.pickle"
python extract_features.py --encoder hipt --prefix "${S}" --device cuda --seed 0
if [ "${ENCODER}" != hipt ]; then
    echo "[$(date '+%F %T')] ${ENCODER} features (GPU) -> embeddings-${ENCODER}.pickle"
    python extract_features.py --encoder "${ENCODER}" --prefix "${S}" --device cuda
fi
fi

echo "[$(date '+%F %T')] total UMI per bin -> umi.pickle, umi_matrix_small.pickle"
python preprocess_compute_umi.py "${S}"

echo "[$(date '+%F %T')] QC clusters: MiniBatchKMeans, 30 clusters of the HIPT features in the tissue mask -> qc_clusters/"
python preprocess_cluster_masked_predict.py --embs "${S}embeddings-hipt.pickle" --mask "${S}mask-small-locs_hs.png" --outdir "${S}qc_clusters/" --method mbkm --n-clusters 30 --random-state 0 --n-init 3 --mbkm-batch-size 1024

echo "[$(date '+%F %T')] QC mask: per cluster, drop bins below UMI percentile ${UMI_PERCENTILE} -> mask-small-qc.png (UMI plots in qc_umi_plots/)"
mkdir -p "${S}qc_umi_plots"
python preprocess_exp1_baseline_umi_filter.py "${S}" --labels "${S}qc_clusters/labels_all.pickle" --umi "${S}umi_matrix_small.pickle" --mask "${S}mask-small-locs_hs.png" --umi_percentile "${UMI_PERCENTILE}" --percentile_method linear --plot_umi --out_prefix "${S}qc_umi_plots/qc" --out_mask "${S}mask-small-qc.png" --out_drop_mask "${S}mask-small-qc_drop.png"

QC_MASK=${QC_MASK:-umi}
if [ "${QC_MASK}" = random_matched ]; then
    # quality-filtering ablation, control arm: same size and per-cluster composition as the UMI QC mask, bins drawn at
    # random from the tissue mask; the UMI mask is kept as mask-small-qc_umi.png
    echo "[$(date '+%F %T')] QC_MASK=random_matched: random bins per cluster, matched to the UMI QC mask -> mask-small-qc.png"
    mv "${S}mask-small-qc.png" "${S}mask-small-qc_umi.png"
    python preprocess_random_matched_mask.py --qc_mask "${S}mask-small-qc_umi.png" --tissue_mask "${S}mask-small-locs_hs.png" --labels "${S}qc_clusters/labels_all.pickle" --out_mask "${S}mask-small-qc.png" --seed "${QC_MASK_SEED:-0}"
elif [ "${QC_MASK}" != umi ]; then
    echo "[ERROR] QC_MASK=${QC_MASK}: umi or random_matched" >&2; exit 2
fi

N_TRAIN_HEG=${N_TRAIN_HEG:-3000}; N_TRAIN_HVG=${N_TRAIN_HVG:-1000}
echo "[$(date '+%F %T')] training genes: top ${N_TRAIN_HEG} by total UMI and top ${N_TRAIN_HVG} by variance -> gene-names.txt (total UMI descending, ties by gene name)"
python preprocess_select_genes.py "${S}" --n_heg "${N_TRAIN_HEG}" --n_hvg "${N_TRAIN_HVG}"

echo "[$(date '+%F %T')] folds: ${N_FOLDS} spatial folds over 8 x 8-superpixel blocks -> mask-small-qc_{train,test}_fold_<k>.png"
python preprocess_generate_kfold_masks_from_mask.py --mask "${S}mask-small-qc.png" --out_prefix "${S}mask-small-qc" --block_size 8 --n_folds "${N_FOLDS}"

echo "[$(date '+%F %T')] preprocessing done"
