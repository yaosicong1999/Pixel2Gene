#!/bin/bash
#BSUB -J hlc_spectrum
#BSUB -o hlc_spectrum.%J.out
#BSUB -e hlc_spectrum.%J.error
source ~/miniconda3/etc/profile.d/conda.sh
conda activate pixel2gene
cd "${P2G_REPO:?set P2G_REPO to the folder of this repository}/paper/post_xenium_visium_hd"; source ../pythonpath.sh
python - <<'PY'
import numpy as np, pandas as pd, pickle, glob
from PIL import Image
Image.MAX_IMAGE_PIXELS=None
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
SM=os.path.expandvars("$HOME/data_revision/Xenium-HLC-stripe-multi")
OUT=f"{SM}/stripe_spectrum"
import os; os.makedirs(OUT, exist_ok=True)

mask=np.array(Image.open(f"{SM}/mask-small-hs.png")); mask=(mask[...,0] if mask.ndim==3 else mask)>0
H,W=mask.shape
obs=np.asarray(pickle.load(open(f"{SM}/umi_matrix_small.pickle","rb")),dtype=np.float32)  # striped total
genes=[g.strip() for g in open(f"{SM}/exp1-p90_self_predict_hipt_raw/exp1-p90/predict-gene-names.txt")][:50]
tsum=np.zeros((H,W),np.float32)
for g in genes:
    tp=f"{SM}/before_stripe/{g}.pickle"
    import os
    if os.path.exists(tp): tsum+=np.nan_to_num(np.asarray(pickle.load(open(tp,"rb")),dtype=np.float32))
good=np.isfinite(obs)&(tsum>0)&mask
ratio=np.full((H,W),np.nan,np.float32); ratio[good]=obs[good]/tsum[good]

prof=np.nanmean(ratio,axis=0)                 # p_i vs x
p=prof.copy(); p[~np.isfinite(p)]=np.nanmean(p)
F=np.abs(np.fft.rfft(p-p.mean()))
print(f"grid W={W}. Full spectrum top peaks (k, period_px, amp):")
order=np.argsort(F)[::-1]
for k in order[:12]:
    if k==0: continue
    print(f"  k={k:3d}  period={W/k:6.1f}px  amp={F[k]:.4f}")

# analytical stripe from actual x coords, stripe_frac=0.08, axis=x, phase=0
locs=pd.read_csv(f"{SM}/locs.tsv",sep="\t",index_col=0)
x=locs.x.values.astype(float); span=x.max()-x.min(); w=0.08*span
sidx=np.floor((x-x.min())/w).astype(int); is_high=(sidx%2)==0
print(f"\nanalytic stripe_frac=0.08: x-span={span:.0f}, band width={w:.0f} coord "
      f"(~{w/16:.1f}px grid), period~{2*w/16:.1f}px grid, expected k~{W/(2*w/16):.2f}")
# band-contrast of empirical p_i using analytic bands (per cell via grid mapping)
r=(locs.y.values//16).astype(int); c=(locs.x.values//16).astype(int)
inb=(r>=0)&(r<H)&(c>=0)&(c<W)
pv=ratio[r[inb],c[inb]]; hi=is_high[inb]
m=np.isfinite(pv)
mh=np.nanmean(pv[m&hi]); ml=np.nanmean(pv[m&~hi])
print(f"empirical p_i:  high-band mean={mh:.3f}  low-band mean={ml:.3f}  "
      f"contrast=(H-L)/(H+L)={(mh-ml)/(mh+ml):.3f}")

plt.figure(figsize=(10,3)); plt.plot(prof,lw=1)
for xx in np.arange(x.min(),x.max(),w):
    plt.axvline((xx-x.min())/16 + c.min()*0, color='r', alpha=0.15)
plt.title("empirical p_i (observed/truth) column profile vs x-grid; red=analytic band edges (frac=0.08)")
plt.xlabel("x grid"); plt.ylabel("p_i")
plt.savefig(f"{OUT}/hlc_pi_profile.png",dpi=140,bbox_inches="tight")
print(f"saved profile plot -> {OUT}/hlc_pi_profile.png")
PY
