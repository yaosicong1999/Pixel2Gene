"""demo/uncertainty.py: per-location uncertainty of a finished Pixel2Gene run (downstream of demo/predict.sh).

  [CONFIG=demo/config.sh] python demo/uncertainty.py [--genes <file>] [--eval_genes <file>] [--reference <folder>]
                                                      [--clusters <pattern>] [--scales 8,16,32] [--q 0.1] [--workers 8]
                                                      [--plots all|<file>|A,B]

Reads CONFIG and MODE / SOURCE (demo/paths.sh). The test-fold masks, QC clusters and measured counts are this sample's
(S); the predictions at its test-fold superpixels are PRED_DIR/qc/oof/, written by the combine step of demo/predict.sh
(in_sample: each by the model not trained there; cross_sample: the combined map of SOURCE's models, so calibration and
test units share one predictor). --oof_dir points to OOF files elsewhere (e.g. evaluation/gene_reliability.py's output).
cross_sample tests the predicted genes that this sample measured (its cnts.parquet); the list is saved in
PRED_DIR/qc/genes_tested.txt.
Output: UQ_DIR (or --out); see uncertainty_quantification/README.md.
"""
import argparse
import os
import subprocess
import sys

SCRIPTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(SCRIPTS, 'uncertainty_quantification'))
import run as uq  # noqa: E402


def read_config(path, names=('S', 'ENCODER', 'N_FOLDS', 'DATASET', 'MODE', 'SOURCE', 'PRED_DIR', 'UQ_DIR', 'OOF_SOURCE')):
    """Values of shell variables after sourcing the config and demo/paths.sh (bash files)."""
    paths = os.path.join(SCRIPTS, 'demo', 'paths.sh')
    cmd = (f'set -a; source "{path}" >/dev/null; source "{paths}" >/dev/null; '
           + '; '.join(f'printf "%s\\0" "${{{n}:-}}"' for n in names))
    out = subprocess.run(['bash', '-c', cmd], capture_output=True, text=True, check=True).stdout.split('\0')
    return dict(zip(names, out))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--oof_dir', default=None); ap.add_argument('--out', default=None)
    ap.add_argument('--genes', default=None); ap.add_argument('--eval_genes', default=None)
    ap.add_argument('--reference', default=None); ap.add_argument('--clusters', default=None)
    ap.add_argument('--scales', default='8,16,32'); ap.add_argument('--null', type=float, default=0.0)
    ap.add_argument('--q', type=float, default=0.1); ap.add_argument('--ties', default='conservative', choices=uq.TIES)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--plots', default=None, help="also one figure per gene in <out>/plots/: 'all', a gene list file, "
                    "or comma-separated genes (uncertainty_quantification/plot.py genes)")
    a = ap.parse_args()
    config = os.environ.get('CONFIG', os.path.join(SCRIPTS, 'demo', 'config.sh'))
    c = read_config(config)
    S, enc, k = c['S'].rstrip('/') + '/', c['ENCODER'] or 'hipt', int(c['N_FOLDS'] or 10)
    mode = c['MODE'] or 'in_sample'
    pred = c['PRED_DIR'] or f'{S}qc_predict_{enc}/'
    oof_dir = a.oof_dir or pred + 'qc/oof/'
    if not os.path.exists(os.path.join(oof_dir, 'oof_predictions.npy')):
        sys.exit(f'no out-of-fold predictions in {oof_dir}. They are written when demo/predict.sh combines the folds. '
                 'For a run combined before that, pass --oof_dir (e.g. the output of evaluation/gene_reliability.py), '
                 'or move qc/ aside, re-predict (CONFIG=... bash demo/predict.sh, GPU) and run this again.')
    print(f'config {config}: S = {S}, ENCODER = {enc}, N_FOLDS = {k}, MODE = {mode}'
          + (f' (models of {c["SOURCE"]})' if mode == 'cross_sample' else ''), flush=True)
    src_file = os.path.join(oof_dir, 'oof_source.txt')
    oof_source = open(src_file).read().strip() if os.path.exists(src_file) else 'fold'
    if oof_source != (c['OOF_SOURCE'] or 'fold'):
        print(f'[WARN] {oof_dir}: predictions are "{oof_source}", MODE={mode} expects "{c["OOF_SOURCE"]}"', flush=True)
    genes = a.genes
    if mode == 'cross_sample':
        # the source's genes that this sample measured: the counts the conformal test calibrates against
        import pyarrow.parquet as pq
        have = set(pq.read_schema(S + 'cnts.parquet').names)
        cand = uq.data.read_lines(a.genes) if a.genes else uq.data.read_lines(os.path.join(oof_dir, 'oof_genes.txt'))
        keep = [g for g in cand if g in have]
        if not keep:
            sys.exit(f'no predicted gene is in {S}cnts.parquet')
        genes = pred + 'qc/genes_tested.txt'
        with open(genes, 'w') as f:
            f.write('\n'.join(keep) + '\n')
        print(f'cross_sample: {len(keep)} of {len(cand)} predicted genes measured in this sample -> {genes}', flush=True)
    scales = tuple(int(x) // 8 for x in a.scales.split(','))
    out = a.out or c['UQ_DIR'] or f'{S}uncertainty_{enc}/'
    uq.run(S, k, out, oof_dir, genes, a.eval_genes, a.reference, a.clusters, scales, a.null, a.q, a.ties, a.workers)
    if a.plots:
        subprocess.run([sys.executable, os.path.join(SCRIPTS, 'uncertainty_quantification', 'plot.py'), 'genes',
                        '--uq', out, '--pred', pred + 'qc/', '--genes', a.plots, '--q', str(a.q),
                        '--workers', str(a.workers)], check=True)


if __name__ == '__main__':
    main()
