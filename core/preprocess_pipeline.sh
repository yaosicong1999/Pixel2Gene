#!/bin/bash
# Standard preprocessing of one dataset, in place: demo/preprocess.sh with INPUT = S = <prefix>.
#   bash core/preprocess_pipeline.sh <prefix> [override.sh]
# A thin wrapper since 2026-11-25. The stand-alone version that produced arm A of the revision-2 benchmark (2026-11-17)
# is commit 56c40af; the last stand-alone version is preprocess_pipeline.sh at the repository root in the frozen tags
# r2-crcp2d-benchmark and pre-cleanup-r2.
# <prefix>: path prefix of the inputs (a folder ending in / or a file prefix); outputs are written next to them, logs in
# <prefix>preprocess_logs/. override.sh: KEY=VALUE lines in the format of repro_config.sh. ST_TECH (sequencing |
# imaging) or QC_UMI_PERCENTILE is required, in the override file or the environment.
set -euo pipefail
CORE=$(cd "$(dirname "$0")" && pwd)
PREF=${1:?usage: $0 <prefix> [override.sh]}
case "${PREF}" in /*) ;; *) PREF="$(pwd)/${PREF}";; esac
set -a; source "${CORE}/repro_config.sh"; [ -n "${2:-}" ] && source "$2"; set +a
if [ -n "${QC_UMI_PERCENTILE:-}" ]; then P=${QC_UMI_PERCENTILE}
elif [ "${ST_TECH:-}" = sequencing ]; then P=${QC_UMI_PERCENTILE_SEQUENCING}
elif [ "${ST_TECH:-}" = imaging ]; then P=${QC_UMI_PERCENTILE_IMAGING}
else echo "ST_TECH (sequencing | imaging) or QC_UMI_PERCENTILE is required" >&2; exit 1; fi
mkdir -p "${PREF}preprocess_logs"
cat > "${PREF}preprocess_logs/config.sh" <<CFG
DATASET=preprocess
INPUT=${PREF}
S=${PREF}
ST_TECH=${ST_TECH:-unset}
UMI_PERCENTILE=${P}
ENCODER=hipt
N_FOLDS=${N_FOLDS}
CONDA_SH=${CONDA_SH:-${HOME}/miniconda3/etc/profile.d/conda.sh}
CONDA_ENV=pixel2gene
LOGDIR=${PREF}preprocess_logs/
CFG
CONFIG="${PREF}preprocess_logs/config.sh" exec bash "${CORE}/../demo/preprocess.sh"
