"""Check that the active conda env satisfies the reproducibility contract (docs/reproducibility.md).

    python check_env.py            # exit 1 on any failure

1. numpy, scipy and scikit-learn use OpenBLAS 0.3.20 (threadpoolctl, checked after each import).
   MKL may be loaded by PyTorch for its own CPU operations; that is expected and not checked here.
2. OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, MKL_NUM_THREADS and NUMEXPR_NUM_THREADS equal
   P2G_THREADS in repro_config.sh (they are conda env variables of the env).
3. check_pillow_decoder.py --strict passes (Pillow decodes JPEG with libjpeg-turbo).
4. torch is the locked build: 2.4.1 for CUDA 12.4 (catches a silent downgrade, e.g. to a CPU build).
   torch.cuda.is_available() is printed; it is False on a node without a GPU, which is not a failure.
"""
import importlib
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from repro_config import cfg, THREAD_VARS  # noqa: E402

BLAS_VERSION = '0.3.20'
TORCH_VERSION, TORCH_CUDA = '2.4.1', '12.4'   # pytorch=2.4.1=py3.8_cuda12.4_cudnn9.1.0_0 in the lock


def blas_pools():
    from threadpoolctl import threadpool_info
    return [p for p in threadpool_info() if p['user_api'] == 'blas']


def main():
    failures = []
    # 1. BLAS of numpy, then scipy, then scikit-learn (each import can load another BLAS)
    for mod in ['numpy', 'scipy.linalg', 'sklearn.cluster']:
        importlib.import_module(mod)
        pools = blas_pools()
        desc = ', '.join(f"{p['internal_api']} {p.get('version')} ({os.path.basename(p['filepath'])}, x{p['num_threads']})" for p in pools)
        ok = bool(pools) and all(p['internal_api'] == 'openblas' and p.get('version') == BLAS_VERSION for p in pools)
        print(f"[{'ok' if ok else 'FAIL'}] BLAS after importing {mod}: {desc or 'none found'}")
        if not ok:
            failures.append(f'BLAS after importing {mod} is not OpenBLAS {BLAS_VERSION}: {desc}')
    import numpy, scipy, sklearn
    print(f'       numpy {numpy.__version__}, scipy {scipy.__version__}, scikit-learn {sklearn.__version__}')
    # 2. thread variables
    want = str(cfg('P2G_THREADS'))
    env = {v: os.environ.get(v) for v in THREAD_VARS}
    ok = all(x == want for x in env.values())
    print(f"[{'ok' if ok else 'FAIL'}] thread variables {env} (repro_config.sh P2G_THREADS={want})")
    if not ok:
        failures.append(f'thread variables differ from P2G_THREADS={want}: {env}')
    # 3. JPEG decoder
    r = subprocess.run([sys.executable, os.path.join(HERE, 'check_pillow_decoder.py'), '--strict'], capture_output=True, text=True)
    print(f"[{'ok' if r.returncode == 0 else 'FAIL'}] check_pillow_decoder.py --strict: {(r.stdout + r.stderr).strip()}")
    if r.returncode != 0:
        failures.append('check_pillow_decoder.py --strict failed')
    # 4. torch build
    try:
        import torch
        ok = torch.__version__.split('+')[0] == TORCH_VERSION and torch.version.cuda == TORCH_CUDA
        print(f"[{'ok' if ok else 'FAIL'}] torch {torch.__version__}, CUDA build {torch.version.cuda} "
              f"(lock: {TORCH_VERSION}, CUDA {TORCH_CUDA}); torch.cuda.is_available(): {torch.cuda.is_available()}")
        if not ok:
            failures.append(f'torch is {torch.__version__} (CUDA {torch.version.cuda}), not {TORCH_VERSION} for CUDA {TORCH_CUDA}')
    except ImportError as e:
        failures.append(f'torch import failed: {e}')
    if failures:
        print('CHECK FAILED:\n  ' + '\n  '.join(failures))
        sys.exit(1)
    print('CHECK PASSED')


if __name__ == '__main__':
    main()
