#!/usr/bin/env bash
# Pixel2Gene environment installer.
#
#   bash env/install_pixel2gene.sh       # exact env from the lock files, then the checks
#
# ENV_NAME (default pixel2gene) must not exist: the installer never modifies an existing env.
# No global conda or pip setting is changed. Needs conda (any install location), linux-64, and network
# access to conda.anaconda.org and pypi.org.
#
# BLAS design: numpy, scipy and scikit-learn use OpenBLAS 0.3.20 through conda-forge's
# libblas/libcblas/liblapack; MKL stays installed only because PyTorch (pytorch channel) links it for
# its own CPU operations. The lock already holds the OpenBLAS builds; it is installed without solving
# (pytorch declares 'blas * mkl', which conflicts with OpenBLAS libblas, so the env cannot be solved).
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)       # env/: the lock files
CORE=$(cd "${HERE}/../core" && pwd)                      # repro_config.sh and the checks
ENV_NAME="${ENV_NAME:-pixel2gene}"
case "${1:-}" in
  "") ;;
  -h|--help) sed -n '2,14p' "${BASH_SOURCE[0]}"; exit 0 ;;
  *) echo "[ERROR] unknown option: $1 (see --help)" >&2; exit 2 ;;
esac
EXPLICIT="${HERE}/environment.pixel2gene.explicit.txt"
PIP_LOCK="${HERE}/requirements.pixel2gene.lock.txt"

STEP="start"
info() { echo "[INFO] $*"; }
warn() { echo "[WARN] $*" >&2; }
die()  { echo "[ERROR] $*" >&2; exit 1; }
trap 'echo "[ERROR] failed during: ${STEP} (line ${LINENO}). A partial env may remain: conda env remove -n ${ENV_NAME}" >&2' ERR

# ---------------------------------------------------------------- preconditions
STEP="preconditions"
command -v conda >/dev/null 2>&1 || die "conda not found on PATH"
CONDA_BASE="$(conda info --base)"
# shellcheck disable=SC1091
source "${CONDA_BASE}/etc/profile.d/conda.sh" || die "cannot source ${CONDA_BASE}/etc/profile.d/conda.sh"
[[ "$(uname -s)-$(uname -m)" == "Linux-x86_64" ]] || die "the lock files are for linux-64 only"
P2G_THREADS="$(sed -n 's/^P2G_THREADS=\([0-9][0-9]*\).*/\1/p' "${CORE}/repro_config.sh")"
[[ -n "${P2G_THREADS}" ]] || die "P2G_THREADS not found in ${CORE}/repro_config.sh"
for f in "${EXPLICIT}" "${PIP_LOCK}" "${CORE}/check_env.py" "${CORE}/check_pillow_decoder.py"; do
  [[ -f "${f}" ]] || die "missing ${f}"
done
if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}" || [[ -e "${CONDA_BASE}/envs/${ENV_NAME}" ]]; then
  die "env '${ENV_NAME}' already exists. This installer never modifies an existing env: remove it" \
      "(conda env remove -n ${ENV_NAME}) or choose another ENV_NAME."
fi
info "env ${ENV_NAME}, threads ${P2G_THREADS}, conda $(conda --version | cut -d' ' -f2) at ${CONDA_BASE}"

# Run a command inside the env (activation applies the env's variables); the caller's PYTHONPATH is ignored.
run_in_env() { ( conda activate "${ENV_NAME}" && unset PYTHONPATH && "$@" ); }

# ---------------------------------------------------------------- exact env from the lock files
STEP="conda packages from ${EXPLICIT##*/}"
info "${STEP}"
conda create -y -n "${ENV_NAME}" --file "${EXPLICIT}"
STEP="pip packages from ${PIP_LOCK##*/} (--no-deps)"
info "${STEP}"
run_in_env python -m pip install --no-deps --no-cache-dir -r "${PIP_LOCK}"

# ---------------------------------------------------------------- thread variables (contract: repro_config.sh)
STEP="thread variables"
info "${STEP}: ${P2G_THREADS}"
conda env config vars set -n "${ENV_NAME}" OMP_NUM_THREADS="${P2G_THREADS}" OPENBLAS_NUM_THREADS="${P2G_THREADS}" \
  MKL_NUM_THREADS="${P2G_THREADS}" NUMEXPR_NUM_THREADS="${P2G_THREADS}" >/dev/null

# ---------------------------------------------------------------- checks
STEP="check_env.py (OpenBLAS 0.3.20 behind numpy/scipy/scikit-learn, thread variables, JPEG decoder --strict)"
info "${STEP}"
run_in_env python "${CORE}/check_env.py"

STEP="package list vs the lock"
lockset() { grep '^http' | sed 's/%21/!/g' | sort; }
ndiff=$(diff <(lockset < "${EXPLICIT}") <(conda list -n "${ENV_NAME}" --explicit --md5 | lockset) | grep -c '^[<>]' || true)
[[ "${ndiff}" == 0 ]] || die "${ENV_NAME} differs from ${EXPLICIT##*/} in ${ndiff} package lines"
info "conda packages identical to ${EXPLICIT##*/}"

trap - ERR
info "Done. Activate with: conda activate ${ENV_NAME}. Do not 'conda install' into it: a solve can switch the BLAS back to MKL; re-create it instead."
