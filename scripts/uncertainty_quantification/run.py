"""Per-location conformal p-values for Pixel2Gene's predictions (method: ../docs/uncertainty_methods.md; inputs:
data.py).

For each gene and scale (8, 16, 32 um), every retained unit is tested once, H0: y <= null (default 0): the folds
are split into halves A (0-4) and B (5-9); units of B are tested against calibration units of A in the same cluster,
then the reverse. Calibration pairs: Pixel2Gene's out-of-fold prediction yhat and the measured count y (the counts the
model was trained on). BH within gene x scale x direction x cluster. A cluster with fewer than max(200, 5% of its
units) calibration units is not tested (p = q = 1).

Outputs in --out:
  maps_<um>um/<gene>.npz   p, q: (H/s, W/s) float32 images of the raw and BH-adjusted p-values (NaN where not tested);
                           score: q as a confidence score from 0 to 1 (conformal.confidence);
                           tested: int8, 1 tested, 0 not tested (its cluster has too few calibration units), -1 no unit
  units_<um>um.npz         row, col, members, half (0 = A), cluster of each unit
  genes.tsv                per gene x scale: units, units in calibrated clusters, detections (q <= --q), share
  clusters.tsv             per scale x direction x cluster: n_calib, n_test, required, calibrated
  families.csv.gz          per gene x scale x direction x cluster x alpha: calls R; V_D = calls with held-out y <= null;
                           P_D = test units with y > null; with --reference also V_O, P_O against those counts
  summary.tsv              per gene set x scale x alpha: the evaluation columns (README.md)
  params.json
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data  # noqa: E402
from conformal import TIES, cluster_pvals, confidence  # noqa: E402

ALPHAS = (0.05, 0.1, 0.2)
G = {}


def unit_sums(u, x):
    return np.bincount(u['inv'], weights=x, minlength=len(u['row']))


def work(j):
    """One gene: write its maps; return its family rows and gene rows."""
    gene = G['genes'][j]
    yh_sp = G['oofT'][j].astype(np.float64)
    y_sp = G['Y'][j].astype(np.float64)
    o_sp = G['O'][j].astype(np.float64) if G['O'] is not None else None
    fams, rows = [], []
    for s, u in G['units'].items():
        y, yh = unit_sums(u, y_sp), unit_sums(u, yh_sp)
        yo = unit_sums(u, o_sp) if o_sp is not None else None
        n = len(y)
        p = np.full(n, np.nan); q = np.full(n, np.nan); calib_unit = np.zeros(n, bool)
        for d in (0, 1):
            cal, tst = u['half'] == d, u['half'] == 1 - d
            pp, qq, rec = cluster_pvals(y[cal], yh[cal], u['cluster'][cal], yh[tst], u['cluster'][tst], u['sizes'],
                                        null=G['null'], ties=G['ties'])
            p[tst] = pp; q[tst] = qq
            ct, yt = u['cluster'][tst], y[tst]
            yot = yo[tst] if yo is not None else None
            for k, n_c, n_t, req, ok in rec:
                sel = ct == k
                if ok:
                    calib_unit[np.flatnonzero(tst)[sel]] = True
                nullD = yt[sel] <= G['null']
                PD = int((~nullD).sum())
                if yot is not None:
                    nullO = yot[sel] <= G['null']
                    PO = int((~nullO).sum())
                for a in ALPHAS:
                    call = qq[sel] <= a
                    r = [gene, 8 * s, d, k, n_c, n_t, req, int(ok), a, int(call.sum()), int((call & nullD).sum()), PD]
                    if yot is not None:
                        r += [int((call & nullO).sum()), PO]
                    fams.append(r)
        det = int((q <= G['q']).sum())
        rows.append([gene, 8 * s, n, int(calib_unit.sum()), det, det / n])
        H, W = u['grid']
        P = np.full((H, W), np.nan, np.float32); Q = np.full((H, W), np.nan, np.float32)
        T = np.full((H, W), -1, np.int8)
        P[u['row'], u['col']] = np.where(calib_unit, p, np.nan); Q[u['row'], u['col']] = np.where(calib_unit, q, np.nan)
        T[u['row'], u['col']] = calib_unit
        np.savez_compressed(f"{G['out']}maps_{8 * s}um/{gene}.npz", p=P, q=Q, score=confidence(Q).astype(np.float32),
                            tested=T)
    return fams, rows


def summarize(F, eval_genes, has_ref):
    """Evaluation columns per gene set x scale x alpha (families with test units; calibrated ones for the FDR)."""
    out = []
    sets = [('all', F)]
    if eval_genes:
        sets.append(('eval', F[F.gene.isin(eval_genes)]))
    for name, f in sets:
        for (sc, a), g in f.groupby(['scale_um', 'alpha']):
            c = g[g.calibrated == 1]
            fdp = np.where(c.R > 0, c.V_D / np.maximum(c.R, 1), 0.0)
            R = g.R.sum()
            r = {'gene_set': name, 'n_genes': g.gene.nunique(), 'scale_um': sc, 'alpha': a,
                 'calibrated_families': len(c), 'uncalibrated_families': int((g.calibrated == 0).sum()),
                 'share_families_with_call': (c.R > 0).mean() if len(c) else np.nan,
                 'within_cluster_FDR_D': fdp.mean() if len(c) else np.nan,
                 'FDP_given_call_family_mean_D': fdp[c.R.to_numpy() > 0].mean() if (c.R > 0).any() else np.nan,
                 'FDP_call_weighted_D': g.V_D.sum() / R if R else np.nan, 'calls': int(R),
                 'power_D': (R - g.V_D.sum()) / g.P_D.sum() if g.P_D.sum() else np.nan}
            if has_ref:
                r['FDP_call_weighted_ref'] = g.V_O.sum() / R if R else np.nan
                r['power_ref'] = (R - g.V_O.sum()) / g.P_O.sum() if g.P_O.sum() else np.nan
            out.append(r)
    return pd.DataFrame(out)


def run(S, n_folds, out, oof_dir, genes_file=None, eval_genes_file=None, reference=None, cluster_pattern=None,
        scales=(1, 2, 4), null=0.0, q=0.1, ties='conservative', workers=8, mask='qc'):
    t0 = time.time()
    S = S.rstrip('/') + '/'; out = out.rstrip('/') + '/'
    if os.path.exists(out + 'params.json'):
        sys.exit(f'{out} holds a finished run; choose another --out')
    fold_img = data.fold_image(S, n_folds, mask)
    coords, fold, rows, n_left_out = data.retained(S, fold_img)
    oof, oof_genes, take = data.load_oof(oof_dir, coords, fold, fold_img.shape)
    genes = oof_genes if not genes_file else [g for g in data.read_lines(genes_file) if g in set(oof_genes)]
    if not genes:
        sys.exit('no gene to test')
    col = [oof_genes.index(g) for g in genes]
    oofT = np.empty((len(genes), len(coords)), np.float16)          # gene-major copy: one contiguous row per gene
    for r0 in range(0, len(coords), 50000):
        oofT[:, r0:r0 + 50000] = np.asarray(oof[take[r0:r0 + 50000]])[:, col].T
    eval_genes = set(data.read_lines(eval_genes_file)) & set(genes) if eval_genes_file else set()
    Y = data.load_counts(S, genes, rows)
    O = None
    if reference:
        ref = reference.rstrip('/') + '/' if os.path.isdir(reference) else reference   # folder or file prefix
        O = data.load_counts(ref, genes, data.count_rows(ref, coords, fold_img.shape))
    sp_cl = None if cluster_pattern else data.superpixel_clusters(S, coords)
    units = {}
    for s in scales:
        img = np.load(cluster_pattern.format(s=s)) if cluster_pattern else None
        units[s] = data.build_units(coords, fold, fold_img.shape, s, sp_cluster=sp_cl, cluster_image=img)
        os.makedirs(f'{out}maps_{8 * s}um', exist_ok=True)
        u = units[s]
        np.savez_compressed(f'{out}units_{8 * s}um.npz', row=u['row'], col=u['col'], members=u['members'],
                            half=u['half'], cluster=u['cluster'])
    print(f'{len(coords)} retained superpixels ({n_left_out} test-fold superpixels with no spot or several left out), '
          f'{len(genes)} genes, scales {[8 * s for s in scales]} um; '
          f'loaded in {time.time() - t0:.0f} s', flush=True)
    G.update({'genes': genes, 'oofT': oofT, 'Y': Y, 'O': O, 'units': units, 'null': float(null),
              'ties': ties, 'q': float(q), 'out': out})
    fams, rows = [], []
    with Pool(workers) as pool:
        for f, r in pool.imap(work, range(len(genes)), chunksize=4):
            fams += f; rows += r
    cols = ['gene', 'scale_um', 'direction', 'cluster', 'n_calib', 'n_test', 'required', 'calibrated', 'alpha', 'R', 'V_D', 'P_D']
    if O is not None:
        cols += ['V_O', 'P_O']
    F = pd.DataFrame(fams, columns=cols)
    F.to_csv(out + 'families.csv.gz', index=False)
    pd.DataFrame(rows, columns=['gene', 'scale_um', 'units', 'units_in_calibrated_clusters', f'detected_q{q:g}',
                                'share_detected']).to_csv(out + 'genes.tsv', sep='\t', index=False, float_format='%.6g')
    C = F[(F.gene == genes[0]) & (F.alpha == ALPHAS[0])][['scale_um', 'direction', 'cluster', 'n_calib', 'n_test', 'required', 'calibrated']]
    C.to_csv(out + 'clusters.tsv', sep='\t', index=False)
    tested = {int(sc): float(g.n_test[g.calibrated == 1].sum() / g.n_test.sum()) for sc, g in C.groupby('scale_um')}
    print('share of units tested (cluster calibration large enough): ' +
          ', '.join(f'{sc} um {v:.3f}' for sc, v in tested.items()), flush=True)
    summarize(F, eval_genes, O is not None).to_csv(out + 'summary.tsv', sep='\t', index=False, float_format='%.6g')
    params = {'S': S, 'oof_dir': oof_dir, 'n_folds': n_folds, 'halves': 'A = folds 0-4, B = folds 5-9, both directions',
              'retained_superpixels': len(coords), 'left_out_not_single_spot': n_left_out, 'genes': len(genes), 'genes_file': genes_file,
              'eval_genes_file': eval_genes_file, 'eval_genes': len(eval_genes), 'reference': reference,
              'clusters': cluster_pattern or f'{S}qc_clusters/labels_all.pickle (majority of members)',
              'scales_um': [8 * s for s in scales], 'mixed_units': {8 * s: units[s]['mixed_units'] for s in scales},
              'share_units_tested': tested,
              'null': null, 'ties': ties, 'q_maps': q, 'alphas': list(ALPHAS),
              'bh': 'gene x scale x direction x cluster', 'min_calibration': 'max(200, 5% of the cluster units)',
              'seconds': round(time.time() - t0)}
    json.dump(params, open(out + 'params.json', 'w'), indent=1)
    print(f'done in {time.time() - t0:.0f} s -> {out}', flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--S', required=True, help='Pixel2Gene work folder (config.sh S)')
    ap.add_argument('--n_folds', type=int, default=10)
    ap.add_argument('--oof_dir', required=True, help='folder with oof_predictions.npy, oof_index.npz, oof_genes.txt')
    ap.add_argument('--out', required=True)
    ap.add_argument('--genes', default=None, help='gene list file (default: every gene in oof_genes.txt)')
    ap.add_argument('--eval_genes', default=None, help='gene list reported separately in summary.tsv')
    ap.add_argument('--reference', default=None, help='folder (or file prefix) of cnts.parquet and locs of reference counts (benchmark)')
    ap.add_argument('--clusters', default=None, help="cluster images per scale, pattern with {s} (default: S's QC clusters)")
    ap.add_argument('--scales', default='8,16,32', help='um, multiples of 8')
    ap.add_argument('--null', type=float, default=0.0); ap.add_argument('--q', type=float, default=0.1)
    ap.add_argument('--ties', default='conservative', choices=TIES); ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args(argv)
    scales = tuple(int(x) // 8 for x in a.scales.split(','))
    run(a.S, a.n_folds, a.out, a.oof_dir, a.genes, a.eval_genes, a.reference, a.clusters, scales, a.null, a.q, a.ties, a.workers)


if __name__ == '__main__':
    main()
