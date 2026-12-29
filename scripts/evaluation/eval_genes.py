"""The evaluation gene list (evaluation/run_evaluation.sh): the requested genes, intersected with the genes predicted
by every run, so that all runs are scored on the same genes.

  --requested FILE   the requested genes, in order (a user file, or the output of core/preprocess_select_genes.py on
                     the input counts: top N_EVAL_HEG by total UMI + top N_EVAL_HVG by variance). Without it: every
                     predicted gene, in the order of the first run.
  --runs FOLDER...   prediction folders: predict-gene-names.txt, else the cnts-super/<gene>.pickle files.
Writes --out and prints one line: requested N, kept K.
"""
import argparse
import os

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--requested', default=None)
ap.add_argument('--runs', nargs='*', default=[])
ap.add_argument('--out', required=True)
a = ap.parse_args()
read = lambda p: [l.strip() for l in open(p) if l.strip()]
pred = []
for r in a.runs:
    r = r.rstrip('/') + '/'
    f = r + 'predict-gene-names.txt'
    pred.append(read(f) if os.path.exists(f) else sorted(x[:-7] for x in os.listdir(r + 'cnts-super') if x.endswith('.pickle')))
common = set(pred[0]).intersection(*pred[1:]) if pred else None
req = read(a.requested) if a.requested else (pred[0] if pred else None)
if req is None:
    raise SystemExit('no evaluation genes: give EVAL_GENES_FILE / N_EVAL_HEG / N_EVAL_HVG or at least one prediction folder')
keep = [g for g in req if common is None or g in common]
with open(a.out, 'w') as f:
    f.write('\n'.join(keep) + '\n')
src = a.requested if a.requested else 'all predicted genes'
print(f'evaluation genes ({src}): requested {len(req)}, kept {len(keep)}'
      + (f' (predicted by all {len(pred)} runs: {len(common)})' if pred else '') + f' -> {a.out}')
