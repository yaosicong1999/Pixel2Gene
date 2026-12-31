"""Cross-sample predictions against trivial baselines.

The cross-sample cosine of /project/pixel2gene/data_revision/claude_cosine_across_samples/ (run_all.sh, LSF job 48560524,
Aug 14 2026) has no reference point. This script scores, for every pair of that run (its datasets.txt: target sample,
prediction folder, mask, number of genes), with the ORIGINAL scoring code imported unchanged from
this folder and ../shared/ (revision_claude_comparison_metrics.calculate_selected,
select_genes, filter_predicted; plot_comparison_downsampled_xenium.load_image_data, handle_locations; utils):
  pixel2gene  the existing cross-sample prediction (<pred_pref>cnts-super/<gene>.pickle)
  constant    one value per gene on the target slide: the gene's mean count per spot of the training sample (cosine
              does not depend on the value); self-check: its cosine must equal sum(y) / (sqrt(n) * ||y||), y = the
              target's observed values on the scored superpixels
  cluster     (optional, --cluster) histology-cluster predictor: k-means (k = 15, seed 0) of the training sample's HIPT
              features (embeddings-hipt-raw.pickle) at its scored superpixels; per cluster the mean observed count of
              the training sample; each target superpixel gets the mean of its nearest cluster centre
Genes and superpixels are exactly those of the original run: select_genes(target, count_df, 0, topN,
<pred_pref>predict-gene-names.txt), then filter_predicted; truth = load_image_data (superpixels holding one spot, inside
the mask); the prediction is masked and kept only where the truth exists, as compute_metrics does. Two scopes:
  refpos  calculate_selected(..., all_spots=False): superpixels with truth > 0 (the original cosine; primary)
  all     calculate_selected(..., all_spots=True): every superpixel with a truth value
Preprocessing inside calculate_selected (unchanged): clip both maps to [0, max(truth)], set outside-mask to NaN, rescale
each to sum 1e6, keep the scope's superpixels, rescale each to sum 1; cosine = dot / (norms); Pearson, Spearman (scipy).

Subcommands:
  score <label> --out <dir> [--cluster]    one pair -> <out>/pairs/<label>/per_gene.tsv, scope.json
  summarize --out <dir>                    all pairs -> <out>/per_gene.tsv, summary.tsv, scope.tsv, reproduction.tsv
Pairs: --datasets <file> in the format of the original run's datasets.txt (label|group|true_pref|pred_pref|method|topN|mask;
the original file holds /home/<user>/... paths of the Aug run; use the TABLE of the current run_all.sh, /project paths), training samples by the method
prefix (P2-to-..., S1R1-to-..., P11-to-...): --train P2=<prefix> --train S1R1=<prefix> --train P11=<prefix>.
Run with the original environment (conda env pixel2gene), whose imports the original scripts need.
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

OLD_RUN = '/project/pixel2gene/data_revision/claude_cosine_across_samples/'
_H = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_H, os.path.join(_H, '..', 'shared'), os.path.join(_H, '..', '..', 'core')]
from revision_claude_comparison_metrics import calculate_selected, select_genes, filter_predicted  # noqa: E402
from plot_comparison_downsampled_xenium import load_image_data, handle_locations  # noqa: E402
from utils import load_pickle, load_mask, load_tsv  # noqa: E402

COS, PEA, SPE = 'Cosine Similarity', 'Pearson Correlation', 'Spearman Correlation'
SCOPES = (('refpos', False), ('all', True))
K, SEED = 15, 0
DEFAULT_TRAIN = ['P2=/project/pixel2gene/visiumhd_heg/CRC-P2-DONE/CRC-P2-',
                 'S1R1=/project/pixel2gene/data_revision/BRCA-S1R1/',
                 'P11=/project/pixel2gene/fuduan_data/P11/']


def read_pairs(path):
    rows = []
    for line in open(path):
        line = line.strip()
        if line:
            label, group, true_pref, pred_pref, method, topn, mask = line.split('|')
            rows.append(dict(label=label, group=group, true_pref=true_pref, pred_pref=pred_pref, method=method,
                             topn=int(topn), mask=mask))
    return {r['label']: r for r in rows}


def mask_name(mask):
    return mask.split('/')[-1].split('.')[0]


def genes_of(p):
    """The original run's gene selection (main() of revision_claude_comparison_metrics.py)."""
    cp = f"{p['true_pref']}count_df.tsv"
    count_df = pd.read_csv(cp, sep='\t') if os.path.isfile(cp) else None
    g, _ = select_genes(p['true_pref'], count_df, 0, p['topn'], f"{p['pred_pref']}predict-gene-names.txt")
    return filter_predicted(g, [p['pred_pref']], [p['method']], [True])


def parquet_columns(path):
    import pyarrow.parquet as pq
    return set(pq.read_schema(path).names)


def train_means(train_pref, genes):
    cols = parquet_columns(f'{train_pref}cnts.parquet')
    have = [g for g in genes if g in cols]
    m = pd.read_parquet(f'{train_pref}cnts.parquet', columns=have).mean(0) if have else pd.Series(dtype=float)
    return m.reindex(genes)


def load_emb(path):
    """(H, W, C) features exactly as the prediction code reads them (impute_by_basic.get_embeddings, emb_type hipt_raw:
    cls, sub, rgb concatenated along axis 0, then transposed (1, 2, 0))."""
    e = load_pickle(path)
    if not isinstance(e, dict):
        raise ValueError(f'{path}: expected a dict of cls / sub / rgb')
    e = np.concatenate([e[k] for k in ('cls', 'sub', 'rgb') if k in e and e[k] is not None], axis=0)
    return e.transpose(1, 2, 0).astype(np.float32)


def cluster_model(train_pref, train_mask, genes):
    """k-means of the training HIPT features at the training superpixels holding one spot inside its mask; per-cluster
    mean counts."""
    from sklearn.cluster import KMeans
    emb = load_emb(f'{train_pref}embeddings-hipt-raw.pickle')
    mask = load_mask(train_mask)
    locs, ridx = handle_locations(train_pref, factor=16)
    assert emb.shape[:2] == mask.shape, f'embedding grid {emb.shape[:2]} vs mask {mask.shape}'
    inside = mask[locs[:, 0], locs[:, 1]]
    locs, ridx = locs[inside], ridx[inside]
    x = emb[locs[:, 0], locs[:, 1]]
    ok = np.isfinite(x).all(1)
    km = KMeans(n_clusters=K, n_init=10, random_state=SEED).fit(x[ok])
    have = parquet_columns(f'{train_pref}cnts.parquet')
    cnt = pd.read_parquet(f'{train_pref}cnts.parquet', columns=[g for g in genes if g in have]).reindex(columns=genes)
    cnt = cnt.to_numpy(np.float64)[ridx[ok]]                 # genes absent from the training sample: NaN
    means = np.vstack([cnt[km.labels_ == c].mean(0) for c in range(K)])
    return km, means, {'n_train_superpixels': int(ok.sum()), 'cluster_sizes': np.bincount(km.labels_, minlength=K).tolist(),
                       'embedding_shape': list(emb.shape)}


def score(a):
    p = read_pairs(a.datasets)[a.label]
    out = f"{a.out.rstrip('/')}/pairs/{p['label']}/"
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    train = dict(s.split('=', 1) for s in a.train)
    src = p['method'].split('-to-')[0]
    train_pref = train[src]
    genes = genes_of(p)
    mask = load_mask(p['mask'])
    locs, ridx = handle_locations(p['true_pref'], factor=16)
    cnts = load_tsv(f"{p['true_pref']}cnts.tsv").iloc[ridx, ] if os.path.isfile(f"{p['true_pref']}cnts.tsv") else None
    tm = train_means(train_pref, genes)
    clus = None
    info = {'pair': p, 'train_pref': train_pref, 'n_genes': len(genes), 'grid': list(mask.shape),
            'n_spots_single': int(len(ridx)), 'n_superpixels_truth': None}
    if a.cluster:
        tmask = a.train_mask.get(src) if a.train_mask else None
        tmask = tmask or f'{train_pref}mask-small-hs.png'
        temb = f'{train_pref}embeddings-hipt-raw.pickle'
        pemb = f"{p['true_pref']}embeddings-hipt-raw.pickle"
        if not (os.path.isfile(temb) and os.path.isfile(pemb) and os.path.isfile(tmask)):
            info['cluster'] = f'skipped: missing {[f for f in (temb, pemb, tmask) if not os.path.isfile(f)]}'
        else:
            km, means, ci = cluster_model(train_pref, tmask, genes)
            emb_t = load_emb(pemb)
            assert emb_t.shape[:2] == mask.shape, f'target embedding grid {emb_t.shape[:2]} vs mask {mask.shape}'
            lab = np.full(mask.shape, -1, int)
            fin = mask & np.isfinite(emb_t).all(2)
            lab[fin] = km.predict(emb_t[fin])
            clus = (lab, means)
            ci['train_mask'] = tmask
            info['cluster'] = ci
    rows = []
    n_truth = None
    for j, gn in enumerate(genes):
        o = load_image_data(gn, p['true_pref'], locs, ridx, mask, counts=cnts).astype(np.float64)
        om = ~np.isnan(o)
        n_truth = int(om.sum()) if n_truth is None else n_truth
        pred = np.where(mask, load_pickle(f"{p['pred_pref']}cnts-super/{gn}.pickle"), np.nan).astype(np.float64)
        pred = np.where(om, pred, np.nan)
        c = tm.get(gn, np.nan)
        cval = c if np.isfinite(c) and c > 0 else 1.0
        const = np.where(om, cval, np.nan)
        r = {'pair': p['label'], 'gene': gn, 'train_mean': c, 'constant_value_used': cval}
        for sc, allsp in SCOPES:
            m = calculate_selected(o, pred, mask, allsp, {COS, PEA, SPE})
            mc = calculate_selected(o, const, mask, allsp, {COS})
            v = om & mask & ~np.isnan(pred) if allsp else om & mask & (o != 0) & ~np.isnan(pred)
            vc = om & mask & (True if allsp else (o != 0))
            y = o[vc]
            r.update({f'n_{sc}': int(v.sum()), f'cos_p2g_{sc}': m[COS], f'cos_const_{sc}': mc[COS],
                      f'cos_const_formula_{sc}': float(y.sum() / (np.sqrt(len(y)) * np.linalg.norm(y))),
                      f'pearson_p2g_{sc}': m[PEA], f'spearman_p2g_{sc}': m[SPE]})
            if clus is not None:
                lab, means = clus
                cl = np.where(om & (lab >= 0), means[np.clip(lab, 0, None), j], np.nan)
                mk = calculate_selected(o, cl, mask, allsp, {COS, PEA, SPE})
                r.update({f'cos_cluster_{sc}': mk[COS], f'pearson_cluster_{sc}': mk[PEA], f'spearman_cluster_{sc}': mk[SPE]})
        rows.append(r)
        if j % 25 == 0:
            print(f"[{j + 1}/{len(genes)}] {gn} cos p2g {r['cos_p2g_refpos']:.4f} const {r['cos_const_refpos']:.4f} "
                  f"({time.time() - t0:.0f} s)", flush=True)
    info['n_superpixels_truth'] = n_truth
    info['seconds'] = round(time.time() - t0)
    pd.DataFrame(rows).to_csv(out + 'per_gene.tsv', sep='\t', index=False, float_format='%.10g')
    json.dump(info, open(out + 'scope.json', 'w'), indent=1, default=str)
    print(f"{p['label']}: {len(genes)} genes, {n_truth} superpixels with truth ({info['seconds']} s)")


def wil(d):
    d = d[np.isfinite(d) & (d != 0)]
    return stats.wilcoxon(d).pvalue if len(d) else np.nan


def summarize(a):
    out = a.out.rstrip('/') + '/'
    pairs = read_pairs(a.datasets)
    per, summ, scope, rep = [], [], [], []
    for lab, p in pairs.items():
        f = f'{out}pairs/{lab}/per_gene.tsv'
        if not os.path.exists(f):
            summ.append({'pair': lab, 'status': 'missing'})
            continue
        t = pd.read_csv(f, sep='\t')
        per.append(t)
        info = json.load(open(f'{out}pairs/{lab}/scope.json'))
        # reproduction against the original per-gene pickle
        pk = f"{OLD_RUN}{lab}/gene_metrics_comparison/{mask_name(p['mask'])}/No.0-No.{p['topn']}_metrics_data.pickle"
        old = pickle.load(open(pk, 'rb'))
        oc = old[COS][p['method']].astype(float)
        same_genes = list(oc.index) == list(t.gene)
        d = np.abs(t.set_index('gene').cos_p2g_refpos - oc.reindex(t.gene).to_numpy())
        rr = {'pair': lab, 'old_pickle': pk, 'n_genes_old': len(oc), 'n_genes_new': len(t), 'same_genes_same_order': same_genes,
              'max_abs_diff_cosine': float(d.max()), 'old_median_cosine': float(oc.median()), 'new_median_cosine': float(t.cos_p2g_refpos.median())}
        for k, col in ((PEA, 'pearson_p2g_refpos'), (SPE, 'spearman_p2g_refpos')):
            if k in old:
                rr[f'max_abs_diff_{col}'] = float(np.abs(t.set_index('gene')[col] - old[k][p['method']].astype(float).reindex(t.gene).to_numpy()).max())
        rr['max_abs_diff_constant_vs_formula_refpos'] = float(np.abs(t.cos_const_refpos - t.cos_const_formula_refpos).max())
        rr['max_abs_diff_constant_vs_formula_all'] = float(np.abs(t.cos_const_all - t.cos_const_formula_all).max())
        rep.append(rr)
        for sc, _ in SCOPES:
            dd = (t[f'cos_p2g_{sc}'] - t[f'cos_const_{sc}']).to_numpy()
            s = {'pair': lab, 'scope': sc, 'primary': sc == 'refpos', 'n_genes': len(t),
                 'median_n_superpixels': float(t[f'n_{sc}'].median()),
                 'median_cos_p2g': t[f'cos_p2g_{sc}'].median(), 'median_cos_constant': t[f'cos_const_{sc}'].median(),
                 'median_diff_p2g_minus_constant': float(np.nanmedian(dd)), 'pct_p2g_gt_constant': 100 * float(np.mean(dd > 0)),
                 'wilcoxon_p': wil(dd),
                 'median_pearson_p2g': t[f'pearson_p2g_{sc}'].median(), 'median_spearman_p2g': t[f'spearman_p2g_{sc}'].median(),
                 'pct_pearson_gt0': 100 * float((t[f'pearson_p2g_{sc}'] > 0).mean())}
            if f'cos_cluster_{sc}' in t:
                dk = (t[f'cos_p2g_{sc}'] - t[f'cos_cluster_{sc}']).to_numpy()
                s.update({'median_cos_cluster': t[f'cos_cluster_{sc}'].median(), 'median_diff_p2g_minus_cluster': float(np.nanmedian(dk)),
                          'pct_p2g_gt_cluster': 100 * float(np.mean(dk > 0)), 'wilcoxon_p_vs_cluster': wil(dk),
                          'median_pearson_cluster': t[f'pearson_cluster_{sc}'].median(),
                          'pct_p2g_pearson_gt_cluster': 100 * float(np.mean((t[f'pearson_p2g_{sc}'] - t[f'pearson_cluster_{sc}']) > 0))})
            summ.append(s)
        scope.append({'pair': lab, 'group': p['group'], 'method': p['method'], 'target': p['true_pref'],
                      'training': info['train_pref'], 'prediction': p['pred_pref'], 'mask': p['mask'],
                      'n_genes': len(t), 'n_superpixels_with_truth': info['n_superpixels_truth'],
                      'grid': 'x'.join(map(str, info['grid'])), 'superpixel_um': 8,
                      'cluster': json.dumps(info.get('cluster')) if 'cluster' in info else ''})
    pd.concat(per, ignore_index=True).to_csv(out + 'per_gene.tsv', sep='\t', index=False, float_format='%.6g')
    pd.DataFrame(summ).to_csv(out + 'summary.tsv', sep='\t', index=False, float_format='%.6g')
    pd.DataFrame(scope).to_csv(out + 'scope.tsv', sep='\t', index=False)
    pd.DataFrame(rep).to_csv(out + 'reproduction.tsv', sep='\t', index=False, float_format='%.6g')
    pd.set_option('display.width', 250)
    print(pd.DataFrame(rep).drop(columns=['old_pickle']).to_string(index=False))
    print(pd.DataFrame(summ).round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    s = sp.add_parser('score')
    s.add_argument('label')
    s.add_argument('--cluster', action='store_true')
    s.add_argument('--train_mask', action='append', default=None, help='SRC=<training mask> (default <train>mask-small-hs.png)')
    m = sp.add_parser('summarize')
    for q in (s, m):
        q.add_argument('--out', required=True)
        q.add_argument('--datasets', required=True)
        q.add_argument('--train', action='append', default=None)
    a = ap.parse_args()
    a.train = a.train or DEFAULT_TRAIN
    if a.cmd == 'score':
        a.train_mask = dict(x.split('=', 1) for x in a.train_mask) if a.train_mask else None
        score(a)
    else:
        summarize(a)


if __name__ == '__main__':
    main()
