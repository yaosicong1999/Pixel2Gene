"""Collect the compute cost of Pixel2Gene runs from their logs (Supplementary Table 2).

Reads, under each root, every log of a pipeline step written since --since:
  LSF reports  <name>.<jobid>.out   ("CPU time", "Max Memory", "Run time", "Successfully completed")
  time -v      <name>.time.txt      (run_with_metrics.sh: user + system time, maximum resident set size)
  GPU samples  <name>.gpu.csv       (run_with_metrics.sh: nvidia-smi every 10 s; memory of the whole GPU, so other
                                     jobs on the same GPU are included: an upper bound)
The step is taken from the file name: preprocess, train_<k>, predict_<k>, combine, uncertainty (others: 'other').

  python collect_run_metrics.py --since 2026-11-20 --out <tsv> <root> [<root> ...]
writes <tsv> (one row per log file) and prints one line per (run folder, step): n logs, mean CPU core-min,
max peak RAM GiB, max GPU memory GiB, mean wall min.
"""
import argparse, datetime, os, re, sys
import pandas as pd

STEP = re.compile(r'^(preprocess|train_\d+|predict_\d+|combine|uncertainty)')


def step_of(name):
    m = STEP.match(name)
    if not m:
        return 'other'
    s = m.group(1)
    return re.sub(r'_\d+$', '', s)


def lsf(path):
    t = open(path, errors='replace').read()
    if 'Resource usage summary' not in t:
        return None
    g = lambda pat: (re.findall(pat, t) or [None])[-1]
    cpu = g(r'CPU time\s*:\s*([\d.]+) sec')
    mem = g(r'Max Memory\s*:\s*([\d.]+) (MB|GB|KB)?')
    run = g(r'Run time\s*:\s*([\d.]+) sec')
    unit = re.findall(r'Max Memory\s*:\s*[\d.]+ (\w+)', t)
    scale = {'KB': 1 / 2**20, 'MB': 1 / 1024, 'GB': 1}.get(unit[-1] if unit else 'MB', 1 / 1024)
    return dict(source='lsf', ok='Successfully completed' in t,
                cpu_min=float(cpu) / 60 if cpu else None,
                ram_gib=float(mem[0] if isinstance(mem, tuple) else mem) * scale if mem else None,
                wall_min=float(run) / 60 if run else None,
                host=g(r'executed on host\(s\) <(?:\d+\*)?([^>]+)>'))


def timev(path):
    """One log can hold several runs of the step (run_with_metrics.sh appends): times are the mean per run, RAM the
    maximum. Failed runs are left out when at least one run succeeded."""
    def el(x):
        p = [float(v) for v in x.split(':')]
        return sum(v * 60 ** i for i, v in enumerate(reversed(p)))
    runs = []
    for b in re.split(r'(?=^\s*Command being timed:)', open(path, errors='replace').read(), flags=re.M):
        g = lambda pat: re.search(pat, b)
        u, s = g(r'User time \(seconds\): ([\d.]+)'), g(r'System time \(seconds\): ([\d.]+)')
        if not (u and s):
            continue
        r = g(r'Maximum resident set size \(kbytes\): (\d+)')
        e = g(r'Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): ([\d:.]+)')
        st = g(r'Exit status: (\d+)')
        runs.append(dict(ok=bool(st) and st[1] == '0', cpu=(float(u[1]) + float(s[1])) / 60,
                         ram=int(r[1]) / 2**20 if r else None, wall=el(e[1]) / 60 if e else None))
    if not runs:
        return None
    ok = runs[-1]['ok']
    runs = [r for r in runs if r['ok']] or runs
    ram = [r['ram'] for r in runs if r['ram'] is not None]
    wall = [r['wall'] for r in runs if r['wall'] is not None]
    return dict(source='time_v', ok=ok, n_runs=len(runs), cpu_min=sum(r['cpu'] for r in runs) / len(runs),
                ram_gib=max(ram) if ram else None, wall_min=sum(wall) / len(wall) if wall else None, host=None)


def gpu(path):
    try:
        d = pd.read_csv(path, skipinitialspace=True)
    except Exception:
        return None
    if d.empty or 'mem.used' not in d:
        return None
    return dict(gpu_gib=pd.to_numeric(d['mem.used'], errors='coerce').max() / 1024,
                gpu_count=d['index'].nunique() if 'index' in d else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('roots', nargs='+')
    ap.add_argument('--since', default='2026-11-20')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    t0 = datetime.datetime.fromisoformat(a.since).timestamp()
    rows = []
    for root in a.roots:
        for dp, dn, fn in os.walk(root, followlinks=False):
            dn[:] = [d for d in dn if d not in ('states', 'qc_clusters', 'figures', '__pycache__')]
            for f in fn:
                p = os.path.join(dp, f)
                if not (f.endswith('.out') or f.endswith('.time.txt') or f.endswith('.gpu.csv')):
                    continue
                try:
                    mt = os.path.getmtime(p)
                except OSError:
                    continue
                if mt < t0 or os.path.getsize(p) > 50e6:
                    continue
                if f.endswith('.out'):
                    r = lsf(p); name = re.sub(r'\.\d+\.out$', '', f)
                elif f.endswith('.time.txt'):
                    r = timev(p); name = f[:-9]
                else:
                    r = gpu(p); name = f[:-8]
                if not r:
                    continue
                rows.append(dict(folder=dp, name=name, step=step_of(name), file=f,
                                 date=datetime.date.fromtimestamp(mt).isoformat(), **r))
    d = pd.DataFrame(rows)
    if d.empty:
        sys.exit('no logs found')
    d.to_csv(a.out, sep='\t', index=False, float_format='%.4g')
    for c in ('cpu_min', 'ram_gib', 'wall_min', 'gpu_gib'):
        if c not in d:
            d[c] = None
    pd.set_option('display.width', 250); pd.set_option('display.max_rows', 2000); pd.set_option('display.max_colwidth', 90)
    for src, sub in d.groupby(d['source'].fillna('gpu_csv')):
        s = sub.groupby(['folder', 'step']).agg(n=('name', 'size'), last=('date', 'max'),
                                                cpu_min=('cpu_min', 'mean'), ram_gib=('ram_gib', 'max'),
                                                gpu_gib=('gpu_gib', 'max'), wall_min=('wall_min', 'mean'))
        s = s.dropna(axis=1, how='all')
        print(f'\n=== {src} ===')
        print(s.round(1).to_string())


if __name__ == '__main__':
    main()
