"""Per-gene metrics of every run on one gene list. Derived from
benchmarks/crcp2d_downsampling/evaluation/score_per_gene.py (tag r2-crcp2d-benchmark): the truth-based metrics are computed as there;
changed: the truth is optional, the evaluation domain comes from the input, Moran's I at 8 um only.

Domain: superpixels of --mask holding exactly one bin of the INPUT data (--input_pref: bins mapped to 16-px
superpixels, superpixels hit by more than one bin dropped); with a truth, only those where the truth is defined too
(exactly one truth bin), so every metric of one evaluation uses the same superpixels. Runs:
  pred      <path>/cnts-super/<gene>.pickle, (H, W) image, set to NaN outside --mask
  observed  counts of <path> (a data prefix) placed on the grid (NaN outside --mask and where no single bin)
Always (truth-free): Moran's I at 8 um of the run's values on the domain (fast_morans_i_with_nans, the Fig. 2b
function, imported unchanged). Descriptive only.
With --truth_pref (the original counts, placed like the observed data and restricted to the domain): per gene and run,
as plot_comparison_downsampled_xenium.calculate_metrics (the Fig. 2b code, dPred path, clip percentile 100): truth and
prediction clipped to [0, max truth]; restricted to superpixels where the truth is defined; bins-all = every such
superpixel where the prediction is defined, bins-truthpos = only those with truth > 0; each vector divided by its sum
over those superpixels; Pearson, Spearman (scipy.stats), cosine, RMSE, MAE. The truth's own Moran's I is stored as run
'original'.

Output: <out>/per_gene_<run>.tsv, one row per gene: MoranI_8um and, with a truth, <metric>_all, <metric>_truthpos,
n_all, n_truthpos. A run whose file already holds every gene is skipped; missing genes are added.
<out>/scoring_params.json binds the folder to one input, truth and mask (md5s); a later run with others stops. Every
run must be defined at every domain superpixel (the run stops otherwise), so all runs are scored on the same
superpixels.

usage (evaluation/run_evaluation.sh):
  python paper/evaluation/score_per_gene.py --input_pref <INPUT> [--truth_pref <TRUTH>] --mask <PREP>mask-small-locs_hs.png \\
      --genes <OUT>eval-gene-names.txt --out <OUT> --model <name>=pred:<folder>/ --model downsampled=observed:<INPUT>
"""
import argparse
import json
import os
import pickle
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy import stats

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in ('shared', '../core', 'baselines'):           # common.py (baselines/), repro_config (core/), Moran's I (shared/)
    if os.path.join(REPO, _p) not in sys.path:
        sys.path.insert(0, os.path.join(REPO, _p))
import common as bc  # noqa: E402
from plot_comparison_downsampled_xenium import fast_morans_i_with_nans, pool_matrix  # noqa: E402  (shared/)

METRICS = ['Pearson', 'Spearman', 'Cosine', 'RMSE', 'MAE']
MORAN = {1: 'MoranI_8um'}
G = {}


def scan_baselines(root):
    """{name: ('pred', folder)} for every <root>/**/params.json next to a cnts-super/ folder."""
    out = {}
    for d, sub, files in os.walk(root):
        if 'params.json' in files and 'cnts-super' in sub:
            out[os.path.relpath(d, root)] = ('pred', d.rstrip('/') + '/')
    return dict(sorted(out.items()))


def image_from_counts(pref, gene, shape, mask):
    locs, rows = G['locs'][pref]
    v = pd.read_parquet(pref + 'cnts.parquet', columns=[gene]).to_numpy(np.float64)[:, 0][rows]
    img = np.full(shape, np.nan)
    img[locs[:, 0], locs[:, 1]] = v
    img[~mask] = np.nan
    return img


def metrics(truth, pred, truthpos):
    t, p = truth.copy(), pred.copy()
    thr = np.nanpercentile(t, 100)
    t, p = np.clip(t, 0, thr), np.clip(p, 0, thr)
    tm = ~np.isnan(truth)
    p[~tm] = np.nan
    valid = tm & ~np.isnan(p)
    if truthpos:
        valid &= t != 0
    if valid.sum() < 2:
        return {k: np.nan for k in METRICS}, int(valid.sum())
    tv, pv = t[valid], p[valid]
    tn, pn = tv / tv.sum(), pv / pv.sum()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r = {'Pearson': stats.pearsonr(tn, pn)[0] if np.ptp(pn) > 0 else np.nan,
             'Spearman': stats.spearmanr(tn, pn)[0] if np.ptp(pn) > 0 else np.nan,
             'Cosine': np.dot(tn, pn) / (np.linalg.norm(tn) * np.linalg.norm(pn)),
             'RMSE': np.sqrt(np.mean((tn - pn) ** 2)), 'MAE': np.mean(np.abs(tn - pn))}
    return r, int(valid.sum())


def morans(img, tm):
    x = np.where(tm, img, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return {lab: fast_morans_i_with_nans(x if s == 1 else pool_matrix(x, s, method='sum')) for s, lab in MORAN.items()}


def work(args):
    gene, todo = args
    mask, truth_pref, dom = G['mask'], G['truth_pref'], G['dom']
    truth = None
    if truth_pref:
        truth = image_from_counts(truth_pref, gene, mask.shape, mask)
        truth[~dom] = np.nan                       # input bins that are also defined in the truth
    rows = []
    for name in todo:
        if name == 'original':
            rows.append({'model': name, 'gene': gene, **morans(truth, dom)})
            continue
        kind, path = G['models'][name]
        if kind == 'pred':
            pred = pickle.load(open(f'{path}cnts-super/{gene}.pickle', 'rb')).astype(np.float64)
            pred = np.where(mask, pred, np.nan)
        else:
            pred = image_from_counts(path, gene, mask.shape, mask)
        undefined = int((dom & np.isnan(pred)).sum())
        if undefined:   # every run must be scored on the same superpixels
            raise ValueError(f'{name}, {gene}: prediction undefined at {undefined} of {int(dom.sum())} domain superpixels')
        row = {'model': name, 'gene': gene}
        if truth is not None:
            for variant, tp in [('all', False), ('truthpos', True)]:
                r, n = metrics(truth, pred, tp)
                row.update({f'{k}_{variant}': v for k, v in r.items()})
                row[f'n_{variant}'] = n
        row.update(morans(pred, dom))
        rows.append(row)
    return rows


def init(state):
    G.update(state)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--input_pref', required=True, help='input (downsampled) data prefix: its bins define the domain')
    ap.add_argument('--truth_pref', default=None, help='original data prefix; without it only the truth-free metrics')
    ap.add_argument('--mask', required=True)
    ap.add_argument('--genes', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--model', action='append', default=[], help='name=pred:<folder>/ or name=observed:<prefix>')
    ap.add_argument('--scan_baselines', default=None, help='add every setting folder under this baselines root')
    ap.add_argument('--only', nargs='*', default=None, help='restrict to these model names')
    ap.add_argument('--workers', type=int, default=48)
    a = ap.parse_args()
    out = a.out.rstrip('/') + '/'
    os.makedirs(out, exist_ok=True)
    genes = bc.read_lines(a.genes)
    models = {}
    for m in a.model:
        name, spec = m.split('=', 1)
        kind, path = spec.split(':', 1)
        models[name] = (kind, path)
    if a.scan_baselines:
        models.update(scan_baselines(a.scan_baselines))
    names = (['original'] if a.truth_pref else []) + list(models)
    if a.only is not None:
        names = [n for n in names if n in set(a.only)]
    fname = lambda n: out + 'per_gene_' + n.replace('/', '__') + '.tsv'
    # scores in <out> are bound to one truth and one mask: refuse to add to them under another
    sp = {'input_pref': os.path.abspath(a.input_pref), 'input_cnts_md5': bc.md5(a.input_pref + 'cnts.parquet'),
          'truth_pref': os.path.abspath(a.truth_pref) if a.truth_pref else None,
          'truth_cnts_md5': bc.md5(a.truth_pref + 'cnts.parquet') if a.truth_pref else None,
          'mask': os.path.abspath(a.mask), 'mask_md5': bc.md5(a.mask)}
    if os.path.exists(out + 'scoring_params.json'):
        old_sp = json.load(open(out + 'scoring_params.json'))
        keys = ('input_cnts_md5', 'truth_cnts_md5', 'mask_md5')
        if {k: old_sp.get(k) for k in keys} != {k: sp[k] for k in keys}:
            sys.exit(f'{out}scoring_params.json: input, truth or mask differ from this run\n old {old_sp}\n new {sp}')
    else:
        json.dump(sp, open(out + 'scoring_params.json', 'w'), indent=1)
    have = {n: set(pd.read_csv(fname(n), sep='\t')['gene']) if os.path.exists(fname(n)) else set() for n in names}
    for n in names:
        if n in models and models[n][0] == 'pred':
            miss = [g for g in genes if not os.path.exists(f'{models[n][1]}cnts-super/{g}.pickle')]
            assert not miss, f'{n}: {len(miss)} genes have no prediction, e.g. {miss[:5]}'
    units = [(g, [n for n in names if g not in have[n]]) for g in genes]
    units = [u for u in units if u[1]]
    print(f'{len(names)} models, {len(genes)} genes; {sum(len(u[1]) for u in units)} (gene, model) pairs to compute', flush=True)
    mask = bc.load_mask(a.mask)
    prefs = [a.input_pref] + ([a.truth_pref] if a.truth_pref else []) + [p for k, p in models.values() if k == 'observed']
    locs = {p: bc.load_bins(p, mask) for p in prefs}
    dom = np.zeros(mask.shape, bool)
    dom[locs[a.input_pref][0][:, 0], locs[a.input_pref][0][:, 1]] = True
    n_in = int(dom.sum())
    if a.truth_pref:                                # one domain for every metric: also defined in the truth
        tdom = np.zeros(mask.shape, bool)
        tdom[locs[a.truth_pref][0][:, 0], locs[a.truth_pref][0][:, 1]] = True
        dom &= tdom
    print(f'domain: {n_in} superpixels of the mask hold exactly one input bin'
          + (f'; {int(dom.sum())} of them also exactly one truth bin (used)' if a.truth_pref else ''), flush=True)
    state = {'mask': mask, 'truth_pref': a.truth_pref, 'models': models, 'locs': locs, 'dom': dom}
    t = time.time()
    rows = []
    with Pool(a.workers, initializer=init, initargs=(state,)) as pool:
        for i, r in enumerate(pool.imap_unordered(work, units, chunksize=1)):
            rows += r
            if (i + 1) % 50 == 0:
                print(f'  {i + 1}/{len(units)} genes, {time.time() - t:.0f} s', flush=True)
    df = pd.DataFrame(rows)
    for n in names:
        new = df[df.model == n].drop(columns='model') if len(df) else pd.DataFrame()
        if not len(new):
            continue
        old = pd.read_csv(fname(n), sep='\t') if os.path.exists(fname(n)) else None
        res = pd.concat([old, new]) if old is not None else new
        present = list(dict.fromkeys(list(res['gene'])))        # keep every gene already scored, not only --genes
        order = [g for g in genes if g in set(present)] + [g for g in present if g not in set(genes)]
        res = res.drop_duplicates('gene', keep='last').set_index('gene').loc[order].reset_index()
        fixed = ['gene'] + [f'{k}_{v}' for v in ('all', 'truthpos') for k in METRICS] + ['n_all', 'n_truthpos'] + list(MORAN.values())
        res = res[[c for c in fixed if c in res] + [c for c in res if c not in fixed]]   # fixed column order
        res.to_csv(fname(n) + '.tmp', sep='\t', index=False, float_format='%.10g')
        os.replace(fname(n) + '.tmp', fname(n))
    info = {'input_pref': a.input_pref, 'truth_pref': a.truth_pref, 'mask': os.path.abspath(a.mask), 'mask_md5': bc.md5(a.mask),
            'genes': os.path.abspath(a.genes), 'genes_md5': bc.md5(a.genes), 'models': models,
            'code': bc.code_info([os.path.abspath(__file__), bc.__file__,
                                  os.path.join(REPO, 'shared', 'plot_comparison_downsampled_xenium.py')]),
            'env': bc.env_info(), 'seconds': round(time.time() - t)}
    log = out + 'runs.jsonl'
    with open(log, 'a') as f:
        f.write(json.dumps(info) + '\n')
    print('DONE', f'{time.time() - t:.0f} s')


if __name__ == '__main__':
    main()
