"""Sprod baseline (Wang et al., Nat. Methods 2022; repo SPROD_REPO, env sprod): input preparation and output
conversion. Copied from benchmarks/crcp2d_downsampling/sprod/sprod_full_run.py (tag r2-crcp2d-benchmark); the computation is unchanged,
only imports, the output folder and the option to reuse existing maps differ. Sprod itself runs unmodified with its
defaults (sprod.py <input> <output> -y batch: image features extracted by Sprod from the H&E image, neighbourhood
radius 0.08 x the section width, numpy seed 0, one BLAS thread); see baselines/run_baselines.sh.

prepare  writes an input folder for sprod.py:
           Counts.txt         bins x genes, raw downsampled counts (tab separated)
           Spot_metadata.csv  X = image row (locs y), Y = image column (locs x) - Sprod's feature extraction
                              reads img[X - r : X + r + 1, Y - r : Y + r + 1] - and Spot_radius = radius.txt (px)
           image.tif          he.jpg decoded with Pillow, written uncompressed (lossless)
           genes_run.txt      the genes of Counts.txt: --genes minus those whose map exists in an --existing folder
         Bins: every bin of locs (the full section).
convert  <run>/denoised_stitched.txt (batch mode) -> <out_root>/run_sprod/cnts-super/<gene>.pickle: every
         single-bin superpixel inside --mask gets the denoised value of its bin; R renames columns
         (make.names), so genes are mapped back by position. Genes found in an --existing folder
         (<folder>/<gene>.pickle) are linked from there instead (a gene's Sprod output does not depend on the other
         genes of the input: denoise.R builds the graph from positions and image features only).

usage (baselines/run_baselines.sh):
  python paper/baselines/sprod_run.py prepare --pref <INPUT> --genes <genes> --mask <mask> --out <work>/input [--existing DIR ...]
  python paper/baselines/sprod_run.py convert --pref <INPUT> --genes <genes> --mask <mask> --run <work> --out_root <OUT_ROOT> [--existing DIR ...]
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from PIL import Image

import common as bc  # baselines/common.py (this folder)


def split_genes(genes, existing):
    """(genes to run, {gene: existing pickle}) - a gene is reused from the first --existing folder that holds its map"""
    have = {}
    for g in genes:
        for d in existing:
            f = os.path.join(d, g + '.pickle')
            if os.path.exists(f):
                have[g] = os.path.abspath(f)
                break
    return [g for g in genes if g not in have], have


def prepare(a):
    out = a.out.rstrip('/') + '/'
    os.makedirs(out, exist_ok=True)
    genes, have = split_genes(bc.read_lines(a.genes), a.existing)
    print(f'Sprod genes: requested {len(genes) + len(have)}, to run {len(genes)}, reused from existing maps {len(have)}')
    with open(out + 'genes_run.txt', 'w') as f:
        f.write(''.join(g + '\n' for g in genes))
    if not genes:
        return
    locs = bc.load_locs(a.pref)
    radius = int(open(a.pref + 'radius.txt').read().strip())
    img = np.array(Image.open(a.pref + 'he.jpg').convert('RGB'))
    info = {'pref': os.path.abspath(a.pref), 'genes': len(genes), 'radius_px': radius, 'image_shape': list(img.shape)}
    yy, xx = locs['y'].to_numpy(float), locs['x'].to_numpy(float)
    sel = np.ones(len(locs), bool)
    y0 = x0 = 0
    idx = locs.index[sel]
    meta = pd.DataFrame({'X': yy[sel] - y0, 'Y': xx[sel] - x0, 'Spot_radius': radius}, index=idx)
    assert (meta.X >= radius).all() and (meta.Y >= radius).all() and (meta.X + radius < img.shape[0]).all() \
        and (meta.Y + radius < img.shape[1]).all(), 'a spot window leaves the image'
    rows = np.flatnonzero(sel)
    cnts = bc.load_counts(a.pref, genes, rows).astype(np.int64)
    pd.DataFrame(cnts, index=idx, columns=genes).to_csv(out + 'Counts.txt', sep='\t')
    meta.to_csv(out + 'Spot_metadata.csv')
    Image.fromarray(img).save(out + 'image.tif')
    info.update({'n_bins': int(sel.sum()), 'tif_shape': list(img.shape), 'cnts_md5': bc.md5(a.pref + 'cnts.parquet'),
                 'he_md5': bc.md5(a.pref + 'he.jpg'), 'code': bc.code_info([os.path.abspath(__file__), bc.__file__]),
                 'env': bc.env_info()})
    json.dump(info, open(out + 'prepare.json', 'w'), indent=1)
    print(json.dumps(info, indent=1))


def convert(a):
    run = a.run.rstrip('/') + '/'
    all_genes = bc.read_lines(a.genes)
    genes, have = split_genes(all_genes, a.existing)
    assert genes == bc.read_lines(run + 'input/genes_run.txt'), 'the genes to run changed since prepare'
    domain = bc.load_mask(a.mask)
    locs, rows = bc.load_bins(a.pref, domain)
    inputs = {'pref': os.path.abspath(a.pref), 'cnts_md5': bc.md5(a.pref + 'cnts.parquet'),
              'mask': os.path.abspath(a.mask), 'mask_md5': bc.md5(a.mask), 'sprod_run': os.path.abspath(run)}
    w = bc.SettingWriter(f"{a.out_root.rstrip('/')}/run_sprod", 'sprod',
                         {'mode': 'batch', 'arguments': 'sprod.py defaults (-y batch)', 'numpy_seed': 0,
                          'threads': 'OPENBLAS/OMP/MKL_NUM_THREADS=1, Pool(16)', 'input_values': 'raw downsampled counts'},
                         inputs, bc.code_info([os.path.abspath(__file__), bc.__file__]), domain)
    if genes:
        barcodes = bc.load_locs(a.pref).index.to_numpy()[rows]
        den = pd.read_csv(run + 'output/denoised_stitched.txt', sep='\t', index_col=0)
        assert den.shape[1] == len(genes), f'{den.shape[1]} denoised columns vs {len(genes)} genes'
        den.columns = genes
        missing = ~pd.Index(barcodes).isin(den.index)
        assert not missing.any(), f'{missing.sum()} mask bins missing from the Sprod output'
        vals = den.loc[barcodes]                                   # mask bins in row-major superpixel order
        assert len(locs) == domain.sum(), 'every mask superpixel must carry exactly one bin'
        for g in w.missing(genes):
            w.save(g, vals[g].to_numpy(np.float64))
    for g, f in have.items():                                      # existing maps: linked, not copied
        if not os.path.lexists(f'{w.sup}{g}.pickle'):
            os.symlink(f, f'{w.sup}{g}.pickle')
    w.finish({'genes_run': len(genes), 'genes_linked': len(have), 'linked_from': sorted({os.path.dirname(f) for f in have.values()})}, all_genes)
    print('DONE', len(genes), 'genes from this run,', len(have), 'linked')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', choices=['prepare', 'convert'])
    ap.add_argument('--pref', required=True)
    ap.add_argument('--genes', required=True)
    ap.add_argument('--mask', required=True)
    ap.add_argument('--out', default=None, help='prepare: the input folder for sprod.py')
    ap.add_argument('--run', default=None, help='convert: the work folder (input/, output/)')
    ap.add_argument('--out_root', default=None, help='convert: folder of run_sprod/')
    ap.add_argument('--existing', nargs='*', default=[], help='folders of existing <gene>.pickle maps to reuse')
    a = ap.parse_args()
    prepare(a) if a.step == 'prepare' else convert(a)


if __name__ == '__main__':
    main()
