"""Reader for repro_config.sh (thread count and seeds of the pipeline) and thread reporting.

    from repro_config import cfg
    cfg('SEED_QC_KMEANS')                   # -> 0 (int)

    python repro_config.py                  # print the settings and the effective threads
    python repro_config.py --json <file>    # also write them as JSON (preprocess_logs/settings.json)

Effective threads are read with threadpoolctl after importing numpy, scipy and scikit-learn
(and torch, if importable), i.e. what a pipeline step actually runs with under the current
environment variables.
"""
import argparse
import hashlib
import json
import os
import re
import sys

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'repro_config.sh')
THREAD_VARS = ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']


def _parse(path):
    out = {}
    for line in open(path):
        m = re.match(r'^\s*([A-Z][A-Z0-9_]*)=(\S*)', line)
        if m:
            v = m.group(2)
            out[m.group(1)] = int(v) if re.fullmatch(r'-?\d+', v) else v
    return out


def override_path():
    """Override file given to preprocess_pipeline.sh (exported as P2G_OVERRIDE), or None."""
    return os.environ.get('P2G_OVERRIDE') or None


def load(path=PATH):
    """KEY=VALUE lines of repro_config.sh (comments and blank lines ignored); ints where possible.
    If preprocess_pipeline.sh was given an override file (P2G_OVERRIDE), its values replace the defaults."""
    out = _parse(path)
    if path == PATH and override_path():
        out.update(_parse(override_path()))
    return out


def cfg(key):
    return load()[key]


def md5(path=PATH):
    return hashlib.md5(open(path, 'rb').read()).hexdigest()


def effective_threads(with_torch=True):
    """Thread pools actually loaded in this process, and the thread variables in its environment."""
    import numpy, scipy.linalg, sklearn.cluster  # noqa: F401  (load BLAS and OpenMP)
    from threadpoolctl import threadpool_info
    pools = [{'user_api': i['user_api'], 'internal_api': i['internal_api'], 'version': i.get('version'),
              'library': os.path.basename(i['filepath']), 'num_threads': i['num_threads']} for i in threadpool_info()]
    info = {'env': {v: os.environ.get(v) for v in THREAD_VARS}, 'threadpools': pools}
    if with_torch:
        try:
            import torch
            info['torch'] = {'num_threads': torch.get_num_threads(), 'num_interop_threads': torch.get_num_interop_threads()}
        except ImportError:
            pass
    return info


def pool_name(p):
    """Short name of a threadpoolctl pool: openblas-0.3.20, libomp, libgomp(scikit-image), openblas(opencv), ..."""
    path = p.get('filepath', '')
    lib = os.path.basename(path)
    if 'opencv_python.libs' in path or (p['internal_api'] == 'openblas' and not p.get('version')):
        return 'openblas(opencv)'
    if p['internal_api'] == 'openblas':
        return f"openblas-{p.get('version')}"
    if lib.startswith('libgomp'):
        return 'libgomp(scikit-image)' if 'scikit_image' in path else 'libgomp'
    if lib.startswith('libomp'):
        return 'libomp'
    return f"{p['internal_api']}({lib})"


def current_pools():
    """Pools loaded in this process now (imports nothing new), plus torch's threads if torch is loaded."""
    from threadpoolctl import threadpool_info
    info = {'env': {v: os.environ.get(v) for v in THREAD_VARS}}
    torch = sys.modules.get('torch')
    if torch is not None:   # first: torch.get_num_threads() can re-apply torch's count to the shared OpenMP runtime
        info['torch'] = {'num_threads': torch.get_num_threads(), 'num_interop_threads': torch.get_num_interop_threads()}
    info['threadpools'] = threadpool_info()
    return info


def thread_summary(info=None):
    """One line, e.g. 'openblas-0.3.20 x96; libomp x48; torch x48 (interop x48)'. Default: this process, now."""
    info = info or current_pools()
    s = [f"{pool_name(p)} x{p['num_threads']}" for p in info['threadpools']]
    if 'torch' in info:
        s.append(f"torch x{info['torch']['num_threads']} (interop x{info['torch']['num_interop_threads']})")
    return '; '.join(s)


def pin_threads():
    """Set every loaded thread pool of this process to the values in repro_config.sh (THREADS_*) and log them.

    Call it in each step's own process after all imports (torch included). torch first
    (set_num_threads also sets the shared LLVM OpenMP pool), then each threadpoolctl pool by library.
    The effective pools are printed and, if P2G_THREADS_REPORT names a file (preprocess_pipeline.sh
    sets it per step), written there for preprocess_log.tsv. Returns the one-line summary."""
    from threadpoolctl import ThreadpoolController
    c = load()
    torch = sys.modules.get('torch')
    libomp = c['THREADS_OPENMP_TORCH'] if torch is not None else c['THREADS_OPENMP']
    if torch is not None:
        # torch shares the LLVM OpenMP runtime with scikit-learn and applies its own thread count to it the first
        # time its threads are queried or used in a thread (lazy init). Give torch the same count as libomp and
        # trigger that init now, so that it cannot undo the libomp pin later.
        torch.set_num_threads(c['THREADS_TORCH'])
        torch.get_num_threads()
    fixed = {'openblas(opencv)': c['THREADS_OPENCV_OPENBLAS'], 'libgomp(scikit-image)': c['THREADS_GOMP'], 'libomp': libomp}
    for lc in ThreadpoolController().lib_controllers:
        name = pool_name({'internal_api': lc.internal_api, 'version': lc.version, 'filepath': lc.filepath})
        n = c['THREADS_OPENBLAS'] if name.startswith('openblas-') else fixed.get(name)
        if n is None:
            print(f'WARNING: pin_threads: no value for pool {name} ({lc.filepath}); left at {lc.num_threads}', file=sys.stderr)
            continue
        lc.set_num_threads(n)
    summary = thread_summary()
    print(f'threads (pinned, repro_config.sh): {summary}')
    report = os.environ.get('P2G_THREADS_REPORT')
    if report:
        with open(report, 'w') as f:
            f.write(summary + '\n')
    return summary


def check_threads(info=None):
    """Warn if the thread variables are missing or differ from P2G_THREADS."""
    info = info or effective_threads()
    want = str(cfg('P2G_THREADS'))
    bad = {k: v for k, v in info['env'].items() if v != want}
    if bad:
        print(f'WARNING: thread variables differ from P2G_THREADS={want} in repro_config.sh: {bad}', file=sys.stderr)
    return not bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--json', default=None, help='also write the report to this file')
    a = ap.parse_args()
    info = effective_threads()
    ov = override_path()
    report = {'repro_config': PATH, 'repro_config_md5': md5(), 'settings': load(),
              'override': ({'path': ov, 'md5': md5(ov), 'values': _parse(ov)} if ov else None),
              'conda_env': os.environ.get('CONDA_DEFAULT_ENV'), 'python': sys.version.split()[0], **info}
    print(json.dumps(report, indent=1))
    print('threads (this process; numpy, scipy, scikit-learn and torch imported; not pinned):', thread_summary(info))
    check_threads(info)
    if a.json:
        json.dump(report, open(a.json, 'w'), indent=1)


if __name__ == '__main__':
    main()
