"""A gene set cut to the set above it (demo/predict.sh, baselines/run_baselines.sh: the predicted genes; the
evaluation genes: evaluation/eval_genes.py).

  --above FILE      the set above, e.g. the training genes (gene-names.txt: total UMI descending, ties by gene name)
  --requested FILE  the requested genes: a user file (PRED_GENES_FILE), or the output of core/preprocess_select_genes.py
                    on the input counts (N_PRED_HEG / N_PRED_HVG). Without it: every gene of --above.
  --max_genes N     keep at most N genes, the first in the order of --above (by total UMI); 0: no limit
Writes --out in the order of --above and prints: requested N, kept K, and how many the limit dropped.
"""
import argparse

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--above', required=True)
ap.add_argument('--requested', default=None)
ap.add_argument('--max_genes', type=int, default=0)
ap.add_argument('--label', default='genes')
ap.add_argument('--out', required=True)
a = ap.parse_args()
read = lambda p: [l.strip() for l in open(p) if l.strip()]
above = read(a.above)
req = read(a.requested) if a.requested else above
want = set(req)
keep = [g for g in above if g in want]
print(f'{a.label} ({a.requested or "every gene of " + a.above}): requested {len(req)}, kept {len(keep)} (within {a.above})')
n = len(keep)
if a.max_genes and n > a.max_genes:
    keep = keep[:a.max_genes]
print(f'{a.label}: max {a.max_genes or "none"}, dropped {n - len(keep)} (lowest total UMI) -> {len(keep)} genes, {a.out}')
with open(a.out, 'w') as f:
    f.write('\n'.join(keep) + '\n')
