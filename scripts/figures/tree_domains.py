"""Fig. 5b, 5e, 8 and the glomerular morphometry (5g, 5h, now supplementary): clusters of the enhanced expression.

  cluster     revision 1's method (cluster_pickle_tree.py): all predicted genes, superpixels of the tissue mask, k-means with 50
              clusters (n_init = 10) -> ward linkage of the centroids -> cut at a distance found by bisection, clusters below 1 %
              of the superpixels joined to the nearest larger one, until k clusters are left. The search can end with fewer:
              HK3039 was asked for 18 and the published panel holds 15. Seed 0 is the figure (revision 1's seed).
  plot        panels in revision 1's colours. Observed (and, in Fig. 8, joint Xenium + Visium HD) clusters do not depend on the model
              and stay as published. <sample>_clusters_enhanced.png: numbers matched one to one to the published enhanced panel.
              ..._mapped.png: matched to the published observed panel, with a shade of the main observed cluster where the
              match is poor (as in Fig. 2c). For CosMx the observed clusters are mostly noise, so this version says little.
  glomeruli   revision 1's rules (revision_clause_count_glomeruli.py): closing (radius 1), holes filled, 8-connected components,
              watershed (seeds 8 superpixels apart, distance map smoothed with sigma 2), area >= 100 superpixels (6,400 um2),
              eccentricity <= 0.92. The glomerular cluster is the one that overlaps best (Jaccard) with the published glomeruli.
              Descriptive only: one section per condition, no P value (letter, R1 #4).

  cluster    --sample HK3039|HK2844|HLC --root <data_revision2>/ [--hlc <dataset>] --out <figures folder>
  plot       --sample ... --out
  glomeruli  --out        -> fig5/glomeruli/{per_glomerulus,summary}.tsv, morphometry.{pdf,png}; fig5/panels/<sample>_glomeruli.png
"""
import argparse
import glob
import json
import os
import pickle
import time

import numpy as np
from PIL import Image, ImageOps

import figpanels as fp
from figpanels import f4
import figdata

UM = 8.0                                                    # one superpixel
TISSUE, GLOM = (222, 221, 220), (136, 61, 56)
# Fig. 8 zooms 1-3: row, column, height, width in the published panel without its 3-px frame
ZOOMS = {'HLC': [(198, 356, 110, 109), (724, 273, 110, 110), (770, 493, 132, 131)]}
PALETTE = {'HK3039': 'Gastric', 'HK2844': 'Gastric', 'HLC': 'HBC'}


def folder(a, sample):
    return f"{a.out.rstrip('/')}/{figdata.CLUSTERS[sample][0]}/"


def run_cluster(a):
    from scipy.cluster.hierarchy import linkage
    from sklearn.cluster import KMeans
    import common as bc
    import sys
    sys.path.insert(0, os.path.join(f4.REPO, 'evaluation'))
    from cluster_nmi import threshold_merge
    from utils import sort_labels
    t0 = time.time()
    _, ds, run, k = figdata.CLUSTERS[a.sample]
    pref, pred, bad = figdata.find(a.root, ds or a.hlc, run)
    if bad:
        raise SystemExit(f'{a.sample}: {bad}')
    mask = bc.load_mask(pref + 'mask-small-hs.png')
    genes = bc.read_lines(pred + 'predict-gene-names.txt')
    sp = np.argwhere(mask)
    x = np.empty((len(sp), len(genes)), np.float32)
    for j, g in enumerate(genes):
        x[:, j] = f4.load_map(pred, g, mask)[mask]
    assert np.isfinite(x).all(), 'predictions undefined inside the tissue mask'
    print(f'{a.sample}: {x.shape[0]} superpixels, {x.shape[1]} genes, {time.time() - t0:.0f} s', flush=True)
    d = f'{folder(a, a.sample)}clusters_{a.sample}/'
    os.makedirs(d, exist_ok=True)
    info = {'sample': a.sample, 'pred': pred, 'genes': len(genes), 'superpixels': len(sp), 'k': k, 'seeds': {}}
    for s in range(a.seeds):
        km = KMeans(n_clusters=50, n_init=10, random_state=s).fit(x)
        lab, t = threshold_merge(linkage(km.cluster_centers_, method='ward'), km.labels_, x, k)
        lab = sort_labels(lab)[0]
        size = np.bincount(lab)
        print(f'seed {s}: {len(size)} clusters (asked for {k}), sizes (%) {np.round(100 * size / len(lab), 2).tolist()}, '
              f'threshold {t:.4g}, {time.time() - t0:.0f} s', flush=True)
        img = np.full(mask.shape, -1, int)
        img[sp[:, 0], sp[:, 1]] = lab
        with open(f'{d}seed{s}.pickle', 'wb') as f:
            pickle.dump(img, f)
        info['seeds'][s] = {'sizes': size.tolist(), 'threshold': float(t)}
        json.dump(info, open(d + 'info.json', 'w'), indent=1)


def published(sample):
    p = f'{fp.HERE}/{figdata.CLUSTERS[sample][0]}/r1_panels/{sample}_clusters_'
    return {s: fp.cluster_labels(fp.read(f'{p}{s}.png'), PALETTE[sample])
            for s in ('observed', 'joint', 'enhanced') if os.path.exists(f'{p}{s}.png')}


def seeds(a, sample):
    return sorted(glob.glob(f'{folder(a, sample)}clusters_{sample}/seed*.pickle'))


def run_plot(a):
    import pandas as pd
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    import figfont
    figfont.use()
    s, plt = a.sample, f4.plt
    out = folder(a, s)
    os.makedirs(out + 'panels', exist_ok=True)
    old = published(s)
    raw = pickle.load(open(seeds(a, s)[0], 'rb'))
    r, c, agree = fp.place(old['enhanced'] >= 0, raw >= 0)
    print(f'{s}: published window starts at row {r}, column {c}; tissue agreement {agree:.4f}')
    assert agree > 0.95, 'the tissue mask does not fit the published panel'
    crop = lambda x: fp.window(x, r, c, old['enhanced'].shape, -1)
    x, k = crop(raw), 20
    new, by_obs = f4.align(old['enhanced'], x, k), f4.align(old['observed'], x, k)
    rgb, tab = f4.mapped_colours(old['observed'], by_obs, k)
    tab[tab.superpixels > 0].to_csv(f'{out}colour_mapping_{s}.tsv', sep='\t', index=False, float_format='%.3f')
    views = [(f'{t}, revision 1', f4.colour(old[t])) for t in old]
    img = {'': f4.colour(new), '_mapped': f4.colour(by_obs, rgb)}
    views += [('enhanced, new', img['']), ('enhanced, new, colours mapped to observed', img['_mapped'])]
    for t, im in img.items():
        ImageOps.expand(Image.fromarray(im), border=3 if s == 'HLC' else 0, fill='black').save(f'{out}panels/{s}_clusters_enhanced{t}.png')
        for i, (zr, zc, h, w) in enumerate(ZOOMS.get(s, []), 1):
            Image.fromarray(im[zr:zr + h, zc:zc + w]).save(f'{out}panels/{s}_clusters_enhanced{t}_zoom{i}.png')
    rows = []
    for f in seeds(a, s):
        y = crop(pickle.load(open(f, 'rb')))
        n = np.bincount(y[y >= 0])
        row = {'sample': s, 'seed': os.path.basename(f)[4:-7], 'clusters': int((n > 0).sum()), 'clusters_r1': len(np.unique(old['enhanced'])) - 1,
               'largest_pct': 100 * n.max() / n.sum(), 'smallest_pct': 100 * n[n > 0].min() / n.sum()}
        for t in list(old) + ['seed0']:
            ref = x if t == 'seed0' else old[t]
            v = (ref >= 0) & (y >= 0)
            row[f'NMI_to_{t}'] = normalized_mutual_info_score(ref[v], y[v])
            row[f'ARI_to_{t}'] = adjusted_rand_score(ref[v], y[v])
        rows.append(row)
    if 'joint' in old:                                       # the published panels against each other, for the text on Fig. 8
        for t in ('observed', 'enhanced'):
            v = (old['joint'] >= 0) & (old[t] >= 0)
            rows.append({'sample': s, 'seed': f'revision 1, {t}', 'NMI_to_joint': normalized_mutual_info_score(old['joint'][v], old[t][v]),
                         'ARI_to_joint': adjusted_rand_score(old['joint'][v], old[t][v])})
        v = (old['joint'] >= 0) & (old['observed'] >= 0) & (x >= 0)       # all three on the same superpixels
        for t, y in (('observed', old['observed']), ('enhanced r1', old['enhanced']), ('enhanced new', x)):
            rows.append({'sample': s, 'seed': f'{t}, shared superpixels', 'NMI_to_joint': normalized_mutual_info_score(old['joint'][v], y[v]),
                         'ARI_to_joint': adjusted_rand_score(old['joint'][v], y[v])})
    t = pd.DataFrame(rows)
    t.to_csv(f'{out}clusters_checks_{s}.tsv', sep='\t', index=False, float_format='%.4f')
    print(t.T.to_string())
    z = ZOOMS.get(s, [])
    fig, ax = plt.subplots(1 + len(z), len(views), figsize=(4.2 * len(views), 7 + 4 * len(z)), squeeze=False,
                           gridspec_kw={'height_ratios': [7] + [4] * len(z)})
    for j, (name, im) in enumerate(views):
        ax[0, j].imshow(im, interpolation='nearest')
        ax[0, j].set_title(f'{s}\n{name}', fontsize=11)
        for i, (zr, zc, h, w) in enumerate(z, 1):
            ax[i, j].imshow(im[zr:zr + h, zc:zc + w], interpolation='nearest')
    for q in ax.flat:
        q.set_axis_off()
    fig.tight_layout()
    fig.savefig(f'{out}clusters_old_vs_new_{s}.png', dpi=150)


def find_glomeruli(m, min_area=100, max_ecc=0.92):
    """mask of the glomerular cluster -> labelled glomeruli (0 = none) and their regions."""
    from scipy import ndimage as ndi
    from skimage import morphology
    from skimage.feature import peak_local_max
    from skimage.measure import regionprops
    from skimage.segmentation import watershed
    m = ndi.binary_fill_holes(morphology.binary_closing(m, morphology.disk(1)))
    lab, _ = ndi.label(m, np.ones((3, 3)))
    dist = ndi.gaussian_filter(ndi.distance_transform_edt(m), 2.0)
    p = peak_local_max(dist, min_distance=8, labels=lab)
    seed = np.zeros(m.shape, np.int32)
    seed[tuple(p.T)] = np.arange(1, len(p) + 1)
    lab = watershed(-dist, seed, mask=m)
    keep = [q for q in regionprops(lab) if q.area >= min_area and q.eccentricity <= max_ecc]
    out = np.zeros(m.shape, np.int32)
    for i, q in enumerate(keep, 1):
        out[q.coords[:, 0], q.coords[:, 1]] = i
    return out, keep


def run_glomeruli(a):
    import pandas as pd
    import figfont
    figfont.use()
    plt = f4.plt
    out = folder(a, 'HK3039')
    os.makedirs(out + 'glomeruli', exist_ok=True)
    os.makedirs(out + 'panels', exist_ok=True)
    rows, per = [], []
    fig, axes = plt.subplots(1, 4, figsize=(17, 7))
    for si, s in enumerate(('HK3039', 'HK2844')):
        im = fp.read(f'{fp.HERE}/fig5/r1_panels/{s}_glomeruli.png').astype(int)
        old_t, old_g = ~(im >= 250).all(-1), ((im - GLOM) ** 2).sum(-1) < 100
        n_old = len(np.unique(find_glomeruli(old_g, 1, 1)[0])) - 1
        for f in seeds(a, s):
            full = pickle.load(open(f, 'rb'))
            r, c, agree = fp.place(old_t, full >= 0)
            old = fp.window(old_g, 0, 0, old_g.shape, False)
            x = fp.window(full, r, c, old.shape, -1)
            size, hit = np.bincount(x[x >= 0]), np.bincount(x[old & (x >= 0)], minlength=x.max() + 1)
            jac = hit / np.maximum(size + old.sum() - hit, 1)
            k = int(jac.argmax())
            lab, reg = find_glomeruli(full == k)
            new = fp.window(lab, r, c, old.shape, 0)
            from scipy.ndimage import label
            ol, no = label(old, np.ones((3, 3)))
            found = sum((new[ol == i] > 0).mean() >= 0.5 for i in range(1, no + 1)) if no < 1000 else np.nan
            mm2 = (full >= 0).sum() * UM ** 2 / 1e6
            area = np.array([q.area for q in reg]) * UM ** 2
            rows.append({'sample': s, 'seed': os.path.basename(f)[4:-7], 'glomerular_cluster_jaccard': jac[k], 'glomeruli': len(reg), 'tissue_mm2': mm2,
                         'density_per_mm2': len(reg) / mm2, 'median_area_um2': np.median(area) if len(area) else np.nan,
                         'q25_area_um2': np.percentile(area, 25) if len(area) else np.nan, 'q75_area_um2': np.percentile(area, 75) if len(area) else np.nan,
                         'n_area_ge_60': len(find_glomeruli(full == k, 60)[1]), 'n_area_ge_80': len(find_glomeruli(full == k, 80)[1]),
                         'published_blobs': no, 'published_blobs_covered_half': found, 'published_glomeruli_split': n_old, 'tissue_agreement': agree})
            if f == seeds(a, s)[0]:
                p = np.full(full.shape + (3,), 255, np.uint8)
                p[full >= 0], p[lab > 0] = TISSUE, GLOM
                p = fp.window(p, r, c, old.shape, 255)
                Image.fromarray(p).save(f'{out}panels/{s}_glomeruli.png')
                per += [{'sample': s, 'glomerulus': i, 'row': q.centroid[0], 'col': q.centroid[1], 'area_um2': q.area * UM ** 2,
                         'eccentricity': q.eccentricity, 'equivalent_diameter_um': (4 * q.area / np.pi) ** 0.5 * UM} for i, q in enumerate(reg, 1)]
                for j, (q, t) in enumerate(((im.astype(np.uint8), 'revision 1'), (p, f'new, n = {len(reg)}'))):
                    axes[2 * si + j].imshow(q)
                    axes[2 * si + j].set_title(f'{s}, {t}')
                    axes[2 * si + j].set_axis_off()
    fig.tight_layout()
    fig.savefig(out + 'glomeruli_old_vs_new.png', dpi=150)
    plt.close(fig)
    rows, per = pd.DataFrame(rows), pd.DataFrame(per)
    rows.to_csv(out + 'glomeruli/summary.tsv', sep='\t', index=False, float_format='%.5g')
    per.to_csv(out + 'glomeruli/per_glomerulus.tsv', sep='\t', index=False, float_format='%.5g')
    print(rows.T.to_string())
    d = rows[rows.seed == '0'].set_index('sample')
    names = {'HK3039': 'HK3039\n(healthy)', 'HK2844': 'HK2844\n(T2D)'}
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.9))
    b = ax[0].boxplot([per.area_um2[per['sample'] == s] / 1e4 for s in names], widths=0.5, patch_artist=True, showfliers=False, medianprops=dict(color='#1A1A1A', lw=1.8))
    for q, col in zip(b['boxes'], ('#72C3CD', '#EE9F92')):
        q.set_facecolor(col)
    rng = np.random.default_rng(0)
    for i, s in enumerate(names, 1):
        y = per.area_um2[per['sample'] == s] / 1e4
        ax[0].scatter(i + rng.uniform(-0.16, 0.16, len(y)), y, s=6, c='#333333', lw=0, alpha=0.45, zorder=3)
    ax[0].set_ylabel('Area of a glomerulus (10$^4$ µm$^2$)', fontsize=11)
    ax[0].set_ylim(0)
    ax[1].bar([1, 2], [d.density_per_mm2[s] for s in names], width=0.5, color=['#72C3CD', '#EE9F92'], edgecolor='#1A1A1A')
    for i, s in enumerate(names, 1):
        ax[1].text(i, d.density_per_mm2[s] * 1.02, f'{d.density_per_mm2[s]:.2f}', ha='center', va='bottom', fontsize=11)
    ax[1].set_ylabel('Glomeruli per mm$^2$ of tissue', fontsize=11)
    ax[1].set_ylim(0, d.density_per_mm2.max() * 1.15)
    for q in ax:
        q.set_xticks([1, 2])
        q.set_xticklabels([f'{names[s]}\nn = {int(d.glomeruli[s])}' for s in names], fontsize=11)
        q.set_xlim(0.4, 2.6)
        q.spines[['top', 'right']].set_visible(False)
    fig.tight_layout(w_pad=3)
    for e in ('pdf', 'png'):
        fig.savefig(f'{out}glomeruli/morphometry.{e}', dpi=300)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', choices=['cluster', 'plot', 'glomeruli'])
    ap.add_argument('--sample', choices=list(figdata.CLUSTERS))
    ap.add_argument('--root')
    ap.add_argument('--hlc', default='')
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    {'cluster': run_cluster, 'plot': run_plot, 'glomeruli': run_glomeruli}[a.step](a)


if __name__ == '__main__':
    main()
