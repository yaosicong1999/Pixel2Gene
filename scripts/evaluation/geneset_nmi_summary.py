"""Collect the gene-set clustering agreement runs (R3 #7/8, part a) of one or more datasets.

Layout per dataset: <dataset>/evaluation_genesets/<set>/{ref_same,ref_all}/seed<s>/fig2c_nmi_icc.tsv (evaluation/cluster_nmi.py)
  ref_same  reference = the original data clustered on the same gene set at seed 0 (fixed for seeds 1-4)
  ref_all   reference = the original data clustered on ALL genes at seed 0 (ALL/ref_same/seed0/labels/original.pickle);
            for the set ALL this is ref_same itself (not run twice)
Writes --out (one table for all datasets): per dataset, set, reference and model, NMI and ARI mean and SD (ddof = 1) over
the seeds found, n_seeds, and the seeds missing; and label_identity.tsv: for each model and seed of the sets with both
references, whether the cluster labels of ref_same and ref_all are identical (they are computed independently and should be).
usage: python evaluation/geneset_nmi_summary.py --dataset crc=<CRC dataset> --dataset mb=<MB dataset> --out <file.tsv>
"""
import argparse
import os
import pickle

import numpy as np
import pandas as pd

SETS = ('H', 'HM', 'ALL')
SEEDS = range(5)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', action='append', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    rows, ident = [], []
    for spec in a.dataset:
        tag, d = spec.split('=', 1)
        g = d.rstrip('/') + '/evaluation_genesets/'
        for st in SETS:
            for ref in ('ref_same', 'ref_all'):
                src = 'ref_same' if (st == 'ALL' and ref == 'ref_all') else ref
                parts, missing = [], []
                for s in SEEDS:
                    f = f'{g}{st}/{src}/seed{s}/fig2c_nmi_icc.tsv'
                    if os.path.exists(f):
                        parts.append(pd.read_csv(f, sep='\t').assign(seed=s))
                    else:
                        missing.append(s)
                if not parts:
                    rows.append({'dataset': tag, 'gene_set': st, 'reference': ref, 'model': '', 'n_seeds': 0,
                                 'seeds_missing': ','.join(map(str, missing))})
                    continue
                t = pd.concat(parts)
                t = t[t.model != 'original']
                for m, q in t.groupby('model', sort=False):
                    rows.append({'dataset': tag, 'gene_set': st, 'reference': ref, 'model': m, 'n_genes': int(q.n_genes.iloc[0]),
                                 'n_seeds': len(q), 'NMI_mean': q.NMI.mean(), 'NMI_sd': q.NMI.std(ddof=1),
                                 'ARI_mean': q.ARI.mean(), 'ARI_sd': q.ARI.std(ddof=1),
                                 'seeds_missing': ','.join(map(str, missing)), 'source': src})
            if st == 'ALL':
                continue
            for s in SEEDS:
                d1, d2 = f'{g}{st}/ref_same/seed{s}/labels/', f'{g}{st}/ref_all/seed{s}/labels/'
                if not (os.path.isdir(d1) and os.path.isdir(d2)):
                    continue
                for fn in sorted(set(os.listdir(d1)) & set(os.listdir(d2))):
                    x, y = (np.asarray(pickle.load(open(p + fn, 'rb'))) for p in (d1, d2))
                    ident.append({'dataset': tag, 'gene_set': st, 'seed': s, 'model': fn[:-7], 'identical': bool(np.array_equal(x, y))})
    out = pd.DataFrame(rows)
    out.to_csv(a.out, sep='\t', index=False, float_format='%.6g')
    pd.DataFrame(ident).to_csv(os.path.join(os.path.dirname(os.path.abspath(a.out)), 'label_identity.tsv'), sep='\t', index=False)
    pd.set_option('display.width', 250)
    print(out.round(4).to_string(index=False))
    if ident:
        print(pd.DataFrame(ident).groupby(['dataset', 'gene_set']).identical.agg(['sum', 'size']).to_string())


if __name__ == '__main__':
    main()
