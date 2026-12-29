"""Cross-sample predictions against trivial baselines (letter R1 #3, R3 #12/13; Fig. R2-10 / R3-7, Supp. Fig. 24).

The cross-sample cosine of the letter (median 0.71-0.80) has no reference point: this script scores, per gene, the
Pixel2Gene cross-sample prediction next to two predictors that know nothing about the target's expression:
  p2g       the cross-sample prediction, <target>/<run>/qc_predict_*/qc/cnts-super/<gene>.pickle
  constant  one value per gene everywhere (the source's mean count per superpixel; cosine does not depend on the
            value). Self-check: its cosine equals sum(y) / (sqrt(n) * ||y||) over the scored superpixels.
  cluster   histology-cluster predictor ("cell-type composition only"): k-means (k = 15, seed 0) of the SOURCE's
            HIPT features (concat cls 192, sub 384, rgb 3 of <source>/preprocess/embeddings-hipt.pickle, the
            features the model was trained on; z-scored with the source's mean and SD) at the source's scored
            superpixels; per cluster the source's mean observed count of each gene; each target superpixel gets the
            mean of its nearest centre (target features from <target>/preprocess/, same z-score).
  insample  (reference, where <target>/in_sample/qc_predict_*/qc/oof/ exists) the target's own in-sample model,
            out-of-fold predictions (each superpixel predicted by the fold that did not train on it).

Superpixels (domain "full"): as evaluation/score_per_gene.py, so p2g reproduces downstream/cross_sample_cosine: 16-px
(8 um) superpixels of <target>/preprocess/mask-small-locs_hs.png that hold exactly one bin of the target's observed
data (truth = <target>/inputs/, or <target>/preprocess/ when inputs/ holds only raw-scale locs). Domain "oof": the
"full" superpixels that also have an in-sample out-of-fold prediction; every predictor is scored there again, so the
in-sample reference is compared on the same superpixels.
Scales: 8 um (superpixel), 16 um and 32 um (sums over 2x2 and 4x4 blocks of domain superpixels, truth and
predictions alike; a block counts if it holds >= 1 domain superpixel).
Metrics, per gene, predictor, domain and scale, computed as score_per_gene.metrics: truth and prediction clipped to
[0, max truth]; scope all = every domain unit, truthpos = units with truth > 0 (the letter's cosine); each vector
divided by its sum; cosine, Pearson (both scopes), Spearman (scope all). Constant: Pearson and Spearman NaN.
Genes: predicted by the cross-sample run AND measured in target and source (and, for domain oof, predicted in-sample).
letter = 1 marks the genes of the letter's cosine (downstream/cross_sample_cosine/<label>/eval-gene-names.txt).

Subcommands
  score <label> --pairs <tsv> --out <dir> [--workers 8]   one pair -> <out>/pairs/<label>/{per_gene.tsv,scope.json}
  summarize --out <dir>                                    all pairs -> <out>/{summary.tsv,per_gene_all.tsv.gz,scope.tsv,check.tsv}
Pairs file (tab separated, '#' comments): label  target  run  source  platform   (target/source relative to --root)
"""
import argparse
import glob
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

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, 'baselines'))
import common as bc  # noqa: E402  (load_mask, load_bins, load_counts, md5, read_lines; FACTOR 16)

SCALES = (1, 2, 4)                 # superpixels per block side: 8, 16, 32 um
UM = {1: 8, 2: 16, 4: 32}
K_CLUSTERS, SEED, FIT_MAX = 15, 0, 200000
G = {}


def data_pref(d):
    """Observed data of a dataset folder: inputs/ if it holds locs at the mask's scale, else preprocess/."""
    i = d + 'inputs/'
    if os.path.exists(i + 'locs.tsv') or os.path.exists(i + 'locs.parquet'):
        return i
    return d + 'preprocess/'


def one(pattern):
    hits = sorted(glob.glob(pattern))
    if len(hits) != 1:
        sys.exit(f'expected one match for {pattern}, found {hits}')
    return hits[0].rstrip('/') + '/'


def emb_file(prep):
    f = prep + 'embeddings-hipt.pickle'
    return f if os.path.exists(f) else prep + 'embeddings-hipt-raw.pickle'


def features_at(prep, sp, shape):
    """(n, 579) float32 features at superpixels sp, without building the full (H, W, 579) array."""
    e = pickle.load(open(emb_file(prep), 'rb'))
    out = []
    for k in ('cls', 'sub', 'rgb'):
        a = np.asarray(e[k])
        if a.shape[1:] != tuple(shape):
            sys.exit(f'{emb_file(prep)}[{k}] grid {a.shape[1:]} differs from the mask grid {shape}')
        out.append(a[:, sp[:, 0], sp[:, 1]].T.astype(np.float32))
    return np.concatenate(out, 1)


def cluster_predictor(src, tgt_prep, tgt_sp, tgt_shape, genes, log):
    """(K, G) cluster means of the source and (n_target,) cluster of each target superpixel."""
    from sklearn.cluster import KMeans
    s_prep = src + 'preprocess/'
    s_mask = bc.load_mask(s_prep + 'mask-small-locs_hs.png')
    s_pref = data_pref(src)
    s_sp, s_rows = bc.load_bins(s_pref, s_mask)
    fs = features_at(s_prep, s_sp, s_mask.shape)
    mu, sd = fs.mean(0), fs.std(0)
    sd[sd == 0] = 1
    fs = (fs - mu) / sd
    rng = np.random.default_rng(SEED)
    fit = fs if len(fs) <= FIT_MAX else fs[np.sort(rng.choice(len(fs), FIT_MAX, replace=False))]
    km = KMeans(K_CLUSTERS, random_state=SEED, n_init=10).fit(fit)
    s_lab = km.predict(fs)
    sizes = np.bincount(s_lab, minlength=K_CLUSTERS)
    means = np.zeros((K_CLUSTERS, len(genes)), np.float64)
    for s in range(0, len(genes), 500):
        x = bc.load_counts(s_pref, genes[s:s + 500], s_rows)            # (n_source, chunk)
        for k in range(K_CLUSTERS):
            means[k, s:s + 500] = x[s_lab == k].mean(0) if sizes[k] else 0
    const = np.zeros(len(genes))
    for s in range(0, len(genes), 500):
        const[s:s + 500] = bc.load_counts(s_pref, genes[s:s + 500], s_rows).mean(0)
    ft = (features_at(tgt_prep, tgt_sp, tgt_shape) - mu) / sd
    t_lab = np.concatenate([km.predict(ft[i:i + 500000]) for i in range(0, len(ft), 500000)])
    log.update({'source_data': s_pref, 'source_features': emb_file(s_prep), 'source_superpixels': int(len(s_sp)),
                'kmeans_fit_superpixels': int(len(fit)), 'source_cluster_sizes': sizes.tolist(),
                'target_cluster_sizes': np.bincount(t_lab, minlength=K_CLUSTERS).tolist()})
    return means, const, t_lab


def blocks(sp, s):
    """Block index of each superpixel at scale s (blocks with >= 1 superpixel, row-major)."""
    if s == 1:
        return np.arange(len(sp)), len(sp)
    b = (sp[:, 0] // s) * (int(sp[:, 1].max()) // s + 1) + sp[:, 1] // s
    _, inv = np.unique(b, return_inverse=True)
    return inv, int(inv.max()) + 1


def metrics(t, p, with_corr=True):
    """score_per_gene.metrics on vectors (every unit defined)."""
    out = {}
    thr = t.max()
    tc, pc = np.clip(t, 0, thr), np.clip(p, 0, thr)
    for scope, keep in (('all', np.ones(len(t), bool)), ('truthpos', tc != 0)):
        n = int(keep.sum())
        out[f'n_{scope}'] = n
        if n < 2 or tc[keep].sum() == 0 or pc[keep].sum() == 0:
            out.update({f'cosine_{scope}': np.nan, f'pearson_{scope}': np.nan})
            if scope == 'all':
                out['spearman_all'] = np.nan
            continue
        tv, pv = tc[keep] / tc[keep].sum(), pc[keep] / pc[keep].sum()
        out[f'cosine_{scope}'] = float(np.dot(tv, pv) / (np.linalg.norm(tv) * np.linalg.norm(pv)))
        flat = np.ptp(pv) == 0
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            out[f'pearson_{scope}'] = np.nan if (flat or not with_corr) else float(stats.pearsonr(tv, pv)[0])
            if scope == 'all':
                out['spearman_all'] = np.nan if (flat or not with_corr) else float(stats.spearmanr(tv, pv)[0])
    return out


def work(chunk):
    """Rows for a chunk of gene indices."""
    sp, rows_t, genes = G['sp'], G['rows_t'], G['genes']
    names = [genes[i] for i in chunk]
    truth = bc.load_counts(G['truth_pref'], names, rows_t).astype(np.float64)     # (n, chunk)
    res = []
    for j, gi in enumerate(chunk):
        g = genes[gi]
        img = pickle.load(open(f"{G['pred']}{g}.pickle", 'rb'))
        preds = {'p2g': np.asarray(img[sp[:, 0], sp[:, 1]], np.float64),
                 'constant': np.full(len(sp), G['const'][gi]),
                 'cluster': G['means'][G['t_lab'], gi]}
        if np.isnan(preds['p2g']).any():
            raise ValueError(f'{g}: p2g undefined at {int(np.isnan(preds["p2g"]).sum())} domain superpixels')
        domains = [('full', np.arange(len(sp)), preds)]
        if G.get('oof') is not None and g in G['oof_col']:
            sel = G['oof_sel']
            d = {k: v[sel] for k, v in preds.items()}
            d['insample'] = np.asarray(G['oof'][G['oof_row'], G['oof_col'][g]], np.float64)
            domains.append(('oof', sel, d))
        for dom, sel, pr in domains:
            t8 = truth[sel, j]
            for s in SCALES:
                inv, nb = G['blocks'][dom][s]
                t = np.bincount(inv, weights=t8, minlength=nb) if s > 1 else t8
                if t.max() <= 0:
                    continue
                for name, p8 in pr.items():
                    p = np.bincount(inv, weights=p8, minlength=nb) if s > 1 else p8
                    r = metrics(t, p, with_corr=name != 'constant')
                    if name == 'constant' and s == 1 and dom == 'full':            # self-check
                        y = t[t > 0]
                        r['constant_formula_truthpos'] = float(y.sum() / (np.sqrt(len(y)) * np.linalg.norm(y)))
                    res.append({'gene': g, 'predictor': name, 'domain': dom, 'scale_um': UM[s], **r})
    return res


def init(state):
    G.update(state)


def score(a):
    pairs = read_pairs(a.pairs)
    if a.label not in pairs.index:
        sys.exit(f'{a.label} not in {a.pairs}')
    p = pairs.loc[a.label]
    root = a.root.rstrip('/') + '/'
    T, S = root + p.target + '/', root + p.source + '/'
    prep = T + 'preprocess/'
    run = T + p.run + '/'
    pred = one(run + 'qc_predict_*/qc/') + 'cnts-super/'
    out = f'{a.out.rstrip("/")}/pairs/{a.label}/'
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    log = {'label': a.label, 'target': T, 'source': S, 'run': run, 'prediction': pred, 'platform': p.platform}
    mask = bc.load_mask(prep + 'mask-small-locs_hs.png')
    truth_pref = data_pref(T)
    sp, rows_t = bc.load_bins(truth_pref, mask)
    log.update({'truth': truth_pref, 'mask': prep + 'mask-small-locs_hs.png', 'superpixels_full': int(len(sp))})
    import pyarrow.parquet as pq
    have_t = set(pq.read_schema(truth_pref + 'cnts.parquet').names)
    have_s = set(pq.read_schema(data_pref(S) + 'cnts.parquet').names)
    predicted = sorted(f[:-7] for f in os.listdir(pred) if f.endswith('.pickle') and not f.startswith('.'))
    genes = [g for g in predicted if g in have_t and g in have_s]
    log.update({'genes_predicted': len(predicted), 'genes_scored': len(genes)})
    if a.max_genes:
        genes = genes[:a.max_genes]
    letter_file = f'{a.cosine_dir.rstrip("/")}/{a.label}/eval-gene-names.txt'
    letter = set(bc.read_lines(letter_file)) if os.path.exists(letter_file) else set()
    log['letter_genes'] = {'file': letter_file if letter else None, 'n': len(letter), 'n_scored': len(letter & set(genes))}
    print(f'[{a.label}] {len(sp)} superpixels, {len(genes)} genes ({len(letter)} letter genes); clustering source',
          flush=True)
    means, const, t_lab = cluster_predictor(S, prep, sp, mask.shape, genes, log)
    state = {'sp': sp, 'rows_t': rows_t, 'genes': genes, 'truth_pref': truth_pref, 'pred': pred, 'const': const,
             'means': means, 't_lab': t_lab, 'blocks': {'full': {s: blocks(sp, s) for s in SCALES}}}
    oof_dirs = sorted(glob.glob(T + 'in_sample/qc_predict_*/qc/oof/'))
    if oof_dirs:
        od = oof_dirs[0]
        z = np.load(od + 'oof_index.npz')
        osp = z['superpixels'].astype(np.int64)
        W = mask.shape[1]
        lin_o, lin_t = osp[:, 0] * W + osp[:, 1], sp[:, 0] * W + sp[:, 1]
        order = np.argsort(lin_o)
        pos = np.searchsorted(lin_o[order], lin_t)
        pos = np.minimum(pos, len(lin_o) - 1)
        hit = lin_o[order][pos] == lin_t
        sel = np.where(hit)[0]
        ogenes = bc.read_lines(od + 'oof_genes.txt')
        state.update({'oof': np.load(od + 'oof_predictions.npy', mmap_mode='r'), 'oof_sel': sel,
                      'oof_row': order[pos[sel]], 'oof_col': {g: i for i, g in enumerate(ogenes)}})
        state['blocks']['oof'] = {s: blocks(sp[sel], s) for s in SCALES}
        log.update({'insample_oof': od, 'superpixels_oof': int(len(sel)),
                    'genes_oof': int(len(set(ogenes) & set(genes)))})
    else:
        log['insample_oof'] = None
    print(f'[{a.label}] clusters done ({time.time() - t0:.0f} s); scoring', flush=True)
    chunks = [list(range(i, min(i + a.chunk, len(genes)))) for i in range(0, len(genes), a.chunk)]
    rows = []
    with Pool(a.workers, initializer=init, initargs=(state,)) as pool:
        for i, r in enumerate(pool.imap_unordered(work, chunks)):
            rows += r
            print(f'  {min((i + 1) * a.chunk, len(genes))}/{len(genes)} genes, {time.time() - t0:.0f} s', flush=True)
    df = pd.DataFrame(rows)
    df.insert(1, 'letter', df['gene'].isin(letter).astype(int))
    df.to_csv(out + 'per_gene.tsv.tmp', sep='\t', index=False, float_format='%.6g')
    os.replace(out + 'per_gene.tsv.tmp', out + 'per_gene.tsv')
    log.update({'seconds': round(time.time() - t0), 'code_md5': bc.md5(os.path.abspath(__file__))})
    json.dump(log, open(out + 'scope.json', 'w'), indent=1, default=str)
    print(f'[{a.label}] done, {len(df)} rows, {time.time() - t0:.0f} s')


def wilcoxon_p(d):
    d = d[~np.isnan(d)]
    if len(d) < 5 or (d == 0).all():
        return np.nan
    return float(stats.wilcoxon(d).pvalue)


def summarize(a):
    out = a.out.rstrip('/') + '/'
    files = sorted(glob.glob(out + 'pairs/*/per_gene.tsv'))
    if not files:
        sys.exit(f'no {out}pairs/*/per_gene.tsv')
    dfs, scopes = [], []
    for f in files:
        lab = f.split('/')[-2]
        d = pd.read_csv(f, sep='\t')
        d.insert(0, 'pair', lab)
        dfs.append(d)
        s = json.load(open(os.path.dirname(f) + '/scope.json'))
        scopes.append({k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in s.items()})
    df = pd.concat(dfs)
    df.to_csv(out + 'per_gene_all.tsv.gz', sep='\t', index=False, float_format='%.6g')
    pd.DataFrame(scopes).to_csv(out + 'scope.tsv', sep='\t', index=False)
    rows = []
    for (pair, dom, um), d in df.groupby(['pair', 'domain', 'scale_um']):
        for gset in ('all', 'letter'):
            dd = d if gset == 'all' else d[d.letter == 1]
            if not len(dd):
                continue
            w = {m: dd.pivot_table(index='gene', columns='predictor', values=m) for m in
                 ('cosine_truthpos', 'cosine_all', 'pearson_all', 'spearman_all')}
            r = {'pair': pair, 'domain': dom, 'scale_um': um, 'gene_set': gset, 'n_genes': len(w['cosine_all'])}
            for m, tab in w.items():
                for pr in tab.columns:
                    if pr == 'constant' and not m.startswith('cosine'):
                        continue
                    r[f'{m}_{pr}_median'] = tab[pr].median()
            for m in ('cosine_truthpos', 'cosine_all'):
                tab = w[m]
                for base in ('constant', 'cluster'):
                    if base in tab and 'p2g' in tab:
                        diff = (tab['p2g'] - tab[base]).to_numpy()
                        r[f'{m}_p2g_minus_{base}_median'] = np.nanmedian(diff)
                        r[f'{m}_pct_p2g_gt_{base}'] = 100 * np.nanmean(diff > 0)
                        r[f'{m}_wilcoxon_p_vs_{base}'] = wilcoxon_p(diff)
                if 'insample' in tab:
                    r[f'{m}_pct_insample_gt_constant'] = 100 * np.nanmean((tab['insample'] - tab['constant']) > 0)
            pa = w['pearson_all']
            if 'p2g' in pa:
                r['pearson_all_pct_p2g_gt0'] = 100 * np.nanmean(pa['p2g'] > 0)
                if 'cluster' in pa:
                    diff = (pa['p2g'] - pa['cluster']).to_numpy()
                    r['pearson_all_pct_p2g_gt_cluster'] = 100 * np.nanmean(diff > 0)
                    r['pearson_all_wilcoxon_p_vs_cluster'] = wilcoxon_p(diff)
                if 'insample' in pa:
                    r['pearson_all_gap_insample_minus_p2g_median'] = np.nanmedian((pa['insample'] - pa['p2g']).to_numpy())
            rows.append(r)
    summ = pd.DataFrame(rows)
    summ.to_csv(out + 'summary.tsv', sep='\t', index=False, float_format='%.4g')
    # checks: the constant self-check, and p2g on the letter genes against downstream/cross_sample_cosine
    chk = []
    for pair, d in df[(df.predictor == 'constant') & (df.domain == 'full') & (df.scale_um == 8)].groupby('pair'):
        r = {'pair': pair, 'constant_formula_max_abs_diff': float(np.nanmax(np.abs(d.cosine_truthpos - d.constant_formula_truthpos)))}
        f = f'{a.cosine_dir.rstrip("/")}/{pair}/per_gene_Pixel2Gene.tsv'
        if os.path.exists(f):
            old = pd.read_csv(f, sep='\t').set_index('gene')['Cosine_truthpos']
            new = df[(df.pair == pair) & (df.predictor == 'p2g') & (df.domain == 'full') & (df.scale_um == 8)].set_index('gene')['cosine_truthpos']
            common = old.index.intersection(new.index)
            r.update({'cosine_run_genes_compared': len(common),
                      'cosine_run_max_abs_diff': float(np.abs(old[common] - new[common]).max()) if len(common) else np.nan})
        chk.append(r)
    pd.DataFrame(chk).to_csv(out + 'check.tsv', sep='\t', index=False, float_format='%.3g')
    key = summ[(summ.domain == 'full') & (summ.scale_um == 8)]
    cols = ['pair', 'gene_set', 'n_genes', 'cosine_truthpos_p2g_median', 'cosine_truthpos_constant_median',
            'cosine_truthpos_cluster_median', 'cosine_truthpos_pct_p2g_gt_constant', 'pearson_all_p2g_median',
            'pearson_all_cluster_median', 'pearson_all_pct_p2g_gt_cluster']
    with pd.option_context('display.width', 250, 'display.max_columns', 30):
        print(key[[c for c in cols if c in key]].to_string(index=False, float_format=lambda v: f'{v:.3f}'))
        print(pd.DataFrame(chk).to_string(index=False))


def read_pairs(path):
    rows = [l.split() for l in open(path) if l.strip() and not l.lstrip().startswith('#')]
    return pd.DataFrame(rows, columns=['label', 'target', 'run', 'source', 'platform']).set_index('label')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    here = os.path.dirname(os.path.abspath(__file__))
    for name in ('score', 'summarize'):
        s = sub.add_parser(name)
        s.add_argument('--out', required=True)
        s.add_argument('--cosine_dir', default='/project/pixel2gene/data_revision2/downstream/cross_sample_cosine/')
        if name == 'score':
            s.add_argument('label')
            s.add_argument('--pairs', default=os.path.join(here, 'pairs.tsv'))
            s.add_argument('--root', default='/project/pixel2gene/data_revision2/')
            s.add_argument('--workers', type=int, default=8)
            s.add_argument('--chunk', type=int, default=50, help='genes per task')
            s.add_argument('--max_genes', type=int, default=0, help='test: first N genes only')
    a = ap.parse_args()
    score(a) if a.cmd == 'score' else summarize(a)


if __name__ == '__main__':
    main()
