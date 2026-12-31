#!/bin/bash
# demo/train.sh: train the fold models on this GPU node, one fold after the other.
#   [CONFIG=demo/config.sh] [FOLDS="0 1"] [ENCODER=uni] bash demo/train.sh
# Needs:    demo/preprocess.sh done (S holds the features, gene list and fold masks).
#   MODE=cross_sample SOURCE=<label> WEIGHTS_DIR=<source qc_train_<ENCODER>/> [CONFIG=...] bash demo/train.sh
# Produces: TRAIN_DIR/qc_fold_<k>/ (model in states/00/model.pt; TRAIN_DIR in demo/paths.sh); logs in OUT_LOGDIR/train_<k>*.
# A fold whose model exists is skipped. Fold k trains with seed 0 x 100 + k.
# WEIGHTS_DIR (config): qc_train_<ENCODER>/ of a finished run; its fold models are loaded (copied into TRAIN_DIR) instead
# of training. MODE=cross_sample never trains: WEIGHTS_DIR is required. MODE=in_sample with WEIGHTS_DIR first checks that
# this run's fold masks equal the source run's (else a fold model would have trained on its own test fold).
# Each loaded model is recorded in <mode folder>/source.txt (fold, time, source folder).
set -euo pipefail
CONFIG=${CONFIG:-$(cd "$(dirname "$0")" && pwd)/config.sh}
source "${CONFIG}"
source "$(cd "$(dirname "$0")" && pwd)/paths.sh"
CORE=$(cd "$(dirname "$0")/../core" && pwd)
set +u; source "${CONDA_SH}"; conda activate "${CONDA_ENV}"; set -u
set -a; source "${CORE}/repro_config.sh"; set +a
export OMP_NUM_THREADS=${P2G_THREADS} OPENBLAS_NUM_THREADS=${P2G_THREADS} MKL_NUM_THREADS=${P2G_THREADS} NUMEXPR_NUM_THREADS=${P2G_THREADS}
export PYTHONHASHSEED CUBLAS_WORKSPACE_CONFIG MPLBACKEND=Agg
export LOSS=${LOSS:-mse}   # read by core/run_train_kfolds.sh
cd "${CORE}"
mkdir -p "${OUT_LOGDIR}"
# the env must meet the reproducibility contract (an older env of the same name would otherwise run silently)
echo "[$(date '+%F %T')] env check: ${CONDA_ENV} ($(command -v python))"
python check_env.py

WEIGHTS_DIR=${WEIGHTS_DIR:-}
if [ "${MODE}" = cross_sample ] && [ -z "${WEIGHTS_DIR}" ]; then
    echo "[ERROR] MODE=cross_sample needs WEIGHTS_DIR: the qc_train_${ENCODER}/ folder of ${SOURCE}" >&2; exit 2
fi
if [ "${MODE}" = in_sample ] && [ -n "${WEIGHTS_DIR}" ] && [ "${VERIFY_FOLDS:-1}" = 1 ]; then
    # the source run's preprocessing folder: <S> of the old layout, or <DATA>/preprocess/ of the new one
    src_run=$(dirname "${WEIGHTS_DIR%/}")/
    [ "$(basename "${src_run}")" = in_sample ] && src_run=$(dirname "${src_run%/}")/preprocess/
    echo "[$(date '+%F %T')] in-sample weights: fold masks of ${S} must equal those of ${src_run}"
    python - "${src_run}" "${S}" ${FOLDS} <<'PY'
import sys
import numpy as np
from PIL import Image
src, dst, folds = sys.argv[1], sys.argv[2], sys.argv[3:]
bad = []
for f in folds:
    for part in ('train', 'test'):
        name = f'mask-small-qc_{part}_fold_{f}.png'
        try:
            a, b = (np.asarray(Image.open(p + name)) for p in (src, dst))
        except FileNotFoundError as e:
            sys.exit(f'[ERROR] {e.filename}: cannot check the folds (VERIFY_FOLDS=0 skips the check)')
        if a.shape != b.shape or (a != b).any():
            bad.append(name)
if bad:
    sys.exit(f'[ERROR] fold masks differ from the source run: {bad}. Its models trained on other folds; '
             'out-of-fold predictions would leak. Re-run preprocessing on the same host, or train instead.')
print(f'fold masks identical for folds {" ".join(folds)}')
PY
fi
for f in ${FOLDS}; do
    echo "[$(date '+%F %T')] train fold ${f} (${ENCODER}, ${EPOCHS} epochs, loss ${LOSS})"
    dst="${TRAIN_DIR}qc_fold_${f}/"
    if [ -n "${WEIGHTS_DIR}" ] && [ ! -f "${dst}states/00/model.pt" ]; then
        src="${WEIGHTS_DIR%/}/qc_fold_${f}/"
        mkdir -p "${dst}states/00"
        cp -p "${src}meta.npz" "${src}model_meta.pkl" "${src}train-gene-names.txt" "${dst}"
        cp -p "${src}states/00/model.pt" "${dst}states/00/model.pt.partial"
        mv "${dst}states/00/model.pt.partial" "${dst}states/00/model.pt"   # model.pt last: it marks the fold as done
        echo "fold ${f}: model loaded from ${src}"
        echo -e "fold ${f}\t$(date '+%F %T')\t${src}" >> "${OUT}source.txt"   # where each fold model came from
    fi
    if [ -f "${dst}states/00/model.pt" ]; then
        echo "skip fold ${f}"
        continue
    fi
    if [ "${MODE}" = cross_sample ]; then
        echo "[ERROR] fold ${f}: no model in ${dst} after loading from WEIGHTS_DIR" >&2; exit 1
    fi
    bash run_with_metrics.sh "${OUT_LOGDIR}train_${f}" bash run_train_kfolds.sh "${S}" "${TRAIN_DIR}" qc "${f}" "${EPOCHS}" "${ENCODER}" 0
done
echo "[$(date '+%F %T')] training done"
