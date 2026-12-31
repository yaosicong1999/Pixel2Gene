"""Where the predictions behind Fig. 5-8 are, relative to data_revision2/. Standard library only, so that
submit_fig5_8.sh can check everything on the login node:  python3 figdata.py <root> [HLC dataset folder]
run: folder of the prediction run in the dataset; 'auto' = the only one found.
"""
import glob
import os
import sys

GENES = {  # figure -> [(name of the panel, gene, dataset, run, zooms as (row, column, height, width) in revision 1's panel)]
    'fig5': [('HK3039_AQP2', 'AQP2', 'cosmx/HK3039', 'in_sample', (577, 635, 162, 162)),
             ('HK3039_TAGLN', 'TAGLN', 'cosmx/HK3039', 'in_sample', (663, 792, 164, 164)),
             ('HK3039_NPHS2', 'NPHS2', 'cosmx/HK3039', 'in_sample', (977, 488, 164, 164)),
             ('HK3039_EMCN', 'EMCN', 'cosmx/HK3039', 'in_sample', (978, 488, 164, 163)),
             ('HK2844_AQP2', 'AQP2', 'cosmx/HK2844', 'in_sample', (1343, 517, 214, 214)),
             ('HK2844_TAGLN', 'TAGLN', 'cosmx/HK2844', 'in_sample', (704, 552, 212, 211)),
             ('HK2844_NPHS2', 'NPHS2', 'cosmx/HK2844', 'in_sample', (801, 467, 212, 212)),
             ('HK2844_EMCN', 'EMCN', 'cosmx/HK2844', 'in_sample', (801, 468, 212, 212))],
    'fig6': [('CRC-P2full_COL1A1', 'COL1A1', 'visiumhd/CRC-P2full', 'auto', None),
             ('CRC-P2full_PIGR', 'PIGR', 'visiumhd/CRC-P2full', 'auto', None),
             ('CRC-P2_ANO7', 'ANO7', 'xenium/CRC-P2', 'in_sample', None),
             ('CRC-P1_ANO7', 'ANO7', 'xenium/CRC-P1', 'cross_sample/from_xenium-CRC-P2', None),
             ('CRC-P5_ANO7', 'ANO7', 'xenium/CRC-P5', 'cross_sample/from_xenium-CRC-P2', None),
             ('LUAD_P24_ANXA2', 'ANXA2', 'visium/LUAD_P24', 'cross_sample/from_LUAD_P11', None)],
    'fig7': [('CRC-P1full_COL1A1', 'COL1A1', 'visiumhd/CRC-P1full', 'auto', None),
             ('CRC-P5full_COL1A1', 'COL1A1', 'visiumhd/CRC-P5full', 'auto', None),
             ('LUAD_P17_CCL5', 'CCL5', 'xenium/LUAD_P17_full', 'cross_sample/from_LUAD_P11', None),
             ('LUAD_P19_CCL5', 'CCL5', 'xenium/LUAD_P19_full', 'cross_sample/from_LUAD_P11', None),
             ('LUAD_P21_CCL5', 'CCL5', 'xenium/LUAD_P21_full', 'cross_sample/from_LUAD_P11', None)]}
# clustered samples: figure, dataset, run, clusters asked for in revision 1
CLUSTERS = {'HK3039': ('fig5', 'cosmx/HK3039', 'in_sample', 18), 'HK2844': ('fig5', 'cosmx/HK2844', 'in_sample', 15),
            'HLC': ('fig8', None, 'auto', 10)}


def find(root, dataset, run, gene=None):
    """-> (preprocess folder, prediction folder, problems)."""
    d = os.path.join(root, dataset)
    pat = ['*/qc_predict_*/qc', '*/*/qc_predict_*/qc'] if run == 'auto' else [run + '/qc_predict_hipt/qc']
    pred = sorted({p for q in pat for p in glob.glob(os.path.join(d, q)) if os.path.isdir(p + '/cnts-super')})
    bad = [f'missing: {d}/preprocess/{f}' for f in ('mask-small-hs.png', 'he.jpg') if not os.path.exists(f'{d}/preprocess/{f}')]
    if len(pred) != 1:
        bad.append(f'{d}: expected one prediction folder for run "{run}", found {pred}')
    elif gene and not os.path.exists(f'{pred[0]}/cnts-super/{gene}.pickle'):
        bad.append(f'missing: {pred[0]}/cnts-super/{gene}.pickle')
    return d + '/preprocess/', pred[0] + '/' if len(pred) == 1 else None, bad


def main():
    root, hlc = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else ''
    for fig, rows in GENES.items():
        for name, gene, ds, run, _ in rows:
            _, pred, bad = find(root, ds, run, gene)
            print(f"{fig}\t{name}\t{'OK' if not bad else 'BAD'}\t{pred if not bad else '; '.join(bad)}")
    for name, (fig, ds, run, k) in CLUSTERS.items():
        ds = ds or hlc
        if not ds:
            print(f'{fig}\tclusters_{name}\tBAD\tdataset folder not known (set HLC=<folder of the post-Xenium Visium HD run>)')
            continue
        _, pred, bad = find(root, ds, run)
        if pred and not os.path.exists(pred + 'predict-gene-names.txt'):
            bad.append(f'missing: {pred}predict-gene-names.txt')
        print(f"{fig}\tclusters_{name}\t{'OK' if not bad else 'BAD'}\t{pred if not bad else '; '.join(bad)}")


if __name__ == '__main__':
    main()
