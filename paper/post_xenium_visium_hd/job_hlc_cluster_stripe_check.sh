#!/bin/bash
#BSUB -J hlc_clstripe
#BSUB -o hlc_clstripe.%J.out
#BSUB -e hlc_clstripe.%J.error
source ~/miniconda3/etc/profile.d/conda.sh
conda activate pixel2gene
cd "${P2G_REPO:?set P2G_REPO to the folder of this repository}/paper/post_xenium_visium_hd"; source ../pythonpath.sh
python - <<'PY'
import os
import numpy as np, pandas as pd, pickle, glob, re
from PIL import Image
Image.MAX_IMAGE_PIXELS=None
SM=os.path.expandvars("$HOME/data_revision/Xenium-HLC-stripe-multi")

# ---- 1) per-cluster drop % per threshold ----
print("=== per-cluster drop % by threshold ===")
rows=[]
for f in sorted(glob.glob(f"{SM}/exp1_baseline_p*_per_cluster_counts.csv"),
                key=lambda p:int(re.search(r'_p(\d+)_',p).group(1))):
    P=int(re.search(r'_p(\d+)_',f).group(1))
    d=pd.read_csv(f)
    pct=100*d.n_drop/d.n_total
    rows.append(dict(percentile=P,n_clusters=len(d),mean_pct=round(pct.mean(),2),
                     min_pct=round(pct.min(),2),max_pct=round(pct.max(),2),
                     spread_pp=round(pct.max()-pct.min(),2),sd_pp=round(pct.std(),2)))
t=pd.DataFrame(rows); print(t.to_string(index=False))
t.to_csv(f"{SM}/per_cluster_drop_uniformity.csv",index=False)

# ---- 2) is the stripe aligned with histology? ----
labels=np.asarray(pickle.load(open(f"{SM}/cluster_locs_hs_fit_predict_all/labels_all.pickle","rb")))
mask=np.array(Image.open(f"{SM}/mask-small-hs.png")); mask=(mask[...,0] if mask.ndim==3 else mask)>0
umi=np.asarray(pickle.load(open(f"{SM}/umi_matrix_small.pickle","rb")),dtype=np.float32)
H,W=mask.shape
# recover stripe k*/phase from observed-UMI column profile ratio proxy
prof=np.nanmean(np.where(mask,umi,np.nan),axis=0)
prof[~np.isfinite(prof)]=np.nanmean(prof)
F=np.fft.rfft(prof-prof.mean())
kmin,kmax=max(3,int(np.ceil(W/120))),int(np.floor(W/20))
k=kmin+int(np.argmax(np.abs(F[kmin:kmax+1])))
comp=2*np.real(F[k]*np.exp(2j*np.pi*k*np.arange(W)/W))/W   # k-component vs x
band_high=comp>0
print(f"\nstripe k={k}, period={W/k:.1f}px; high-band cols={band_high.sum()}/{W}")

bandmap=np.broadcast_to(band_high[None,:],(H,W))
valid=mask&(labels!=-1)
out=[]
for cl in np.unique(labels[valid]):
    sel=valid&(labels==cl)
    n=int(sel.sum())
    frac_low=float((sel&~bandmap).sum())/max(n,1)
    out.append(dict(cluster=int(cl),n_bins=n,frac_in_low_band=round(frac_low,3)))
o=pd.DataFrame(out)
print("\n=== fraction of each cluster's bins falling in LOW stripe bands ===")
print(o.to_string(index=False))
print(f"\nacross clusters: min={o.frac_in_low_band.min():.3f} max={o.frac_in_low_band.max():.3f} "
      f"mean={o.frac_in_low_band.mean():.3f} sd={o.frac_in_low_band.std():.3f}")
o.to_csv(f"{SM}/stripe_vs_cluster_overlap.csv",index=False)
PY
