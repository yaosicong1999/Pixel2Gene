#!/bin/bash
# run_pixel2gene.sh: the whole pipeline in one command (demo/README.md).
#   [CONFIG=demo/config.sh] bash run_pixel2gene.sh          # preprocess, train, predict + combine on this GPU node
#   [CONFIG=demo/config.sh] bash run_pixel2gene.sh --lsf    # submit the same steps to LSF (demo/submit_lsf.sh)
set -euo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
export CONFIG=$(realpath "${CONFIG:-${ROOT}/demo/config.sh}")
case "${1:-}" in
    --lsf) exec bash "${ROOT}/demo/submit_lsf.sh";;
    "") ;;
    *) echo "usage: [CONFIG=demo/config.sh] bash run_pixel2gene.sh [--lsf]" >&2; exit 2;;
esac
bash "${ROOT}/demo/preprocess.sh"
bash "${ROOT}/demo/train.sh"
bash "${ROOT}/demo/predict.sh"
