"""Moran's I at 8, 16 and 32 um (sum pooling 1x, 2x, 4x of the 8 um superpixels; revision 1 Fig. 2 and Methods) for
the runs of one evaluation/run_evaluation.sh folder. score_per_gene.py computes 8 um only; this runs the same code
(evaluation/score_per_gene.py, imported) with the three scales, into a separate folder, so the main scores are untouched.

The settings are those of the evaluation (its scoring_params.json: input, truth, mask; eval-gene-names.txt; the model
paths in its runs.jsonl). --replace OLD=NEW rewrites path prefixes of folders that moved since (checked: every path
must exist). Pooling: blocks of s x s superpixels summed (pool_matrix of shared/plot_comparison_downsampled_xenium.py,
a block with any undefined superpixel is undefined); the grid is cropped to a multiple of s first.
usage:
  python paper/evaluation/moran_multiscale.py --eval_dir <evaluation/> --names downsampled hipt sprod \\
      [--replace /project/pixel2gene/data_revision2/CRC-P2-downsampled/=/project/pixel2gene/data_revision2/ACTIVE/CRC-P2-downsampled/]
Writes <eval_dir>/moran_multiscale/per_gene_<name>.tsv (columns MoranI_8um, MoranI_16um, MoranI_32um; plus the other
per-gene metrics of score_per_gene.py), original included.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import score_per_gene as sp  # noqa: E402

_pool = sp.pool_matrix


def pool_cropped(m, s, method='sum'):
    a, b = (m.shape[0] // s) * s, (m.shape[1] // s) * s
    return _pool(m[:a, :b], s, method=method)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--eval_dir', required=True)
    ap.add_argument('--names', nargs='+', required=True, help='model names of the evaluation (original is added)')
    ap.add_argument('--replace', action='append', default=[], help='OLD=NEW path prefix')
    ap.add_argument('--out', default=None, help='default <eval_dir>/moran_multiscale/')
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    E = a.eval_dir.rstrip('/') + '/'
    out = a.out or E + 'moran_multiscale/'
    rep = [r.split('=', 1) for r in a.replace]

    def fix(p):
        for old, new in rep:
            if p and p.startswith(old):
                p = new + p[len(old):]
        return p

    par = json.load(open(E + 'scoring_params.json'))
    models = {}
    for line in open(E + 'runs.jsonl'):
        models.update(json.loads(line).get('models', {}))
    inp, truth, mask = fix(par['input_pref']), fix(par['truth_pref']), fix(par['mask'])
    inp, truth = [p + '/' if os.path.isdir(p) else p for p in (inp, truth)]   # abspath drops the slash of a folder
    argv = ['--input_pref', inp, '--truth_pref', truth, '--mask', mask,
            '--genes', E + 'eval-gene-names.txt', '--out', out, '--workers', str(a.workers), '--only', 'original']
    missing = []
    for n in a.names:
        if n not in models:
            sys.exit(f'{n}: not in {E}runs.jsonl (models there: {sorted(models)})')
        kind, path = models[n]
        path = fix(path)
        chk = path + ('cnts-super' if kind == 'pred' else 'cnts.parquet')
        if not os.path.exists(chk):
            missing.append(chk)
        argv += ['--model', f'{n}={kind}:{path}']
        argv.insert(argv.index('--only') + 1, n)
    for p in (truth + 'cnts.parquet', mask, inp + 'cnts.parquet'):
        if not os.path.exists(p):
            missing.append(p)
    if missing:
        sys.exit('missing (add --replace OLD=NEW):\n  ' + '\n  '.join(missing))
    sp.MORAN = {1: 'MoranI_8um', 2: 'MoranI_16um', 4: 'MoranI_32um'}
    sp.pool_matrix = pool_cropped
    print('score_per_gene.py', ' '.join(argv), flush=True)
    sys.argv = ['score_per_gene.py'] + argv
    sp.main()


if __name__ == '__main__':
    main()
