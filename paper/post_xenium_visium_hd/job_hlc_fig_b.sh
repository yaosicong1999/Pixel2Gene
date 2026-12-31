#!/bin/bash
#BSUB -J hlc_fig_b
#BSUB -o hlc_fig_b.%J.out
#BSUB -e hlc_fig_b.%J.error
source ~/miniconda3/etc/profile.d/conda.sh
conda activate pixel2gene
cd "${P2G_REPO:?set P2G_REPO to the folder of this repository}/paper/post_xenium_visium_hd"; source ../pythonpath.sh
python - <<'PY'
import numpy as np, pickle, os
from PIL import Image
Image.MAX_IMAGE_PIXELS=None
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
SM=os.path.expandvars("$HOME/data_revision/Xenium-HLC-stripe-multi")
OUT=f"{SM}/stripe_bandcontrast_top50expr"
mask=np.array(Image.open(f"{SM}/mask-small-hs.png")); mask=(mask[...,0] if mask.ndim==3 else mask)>0
def L(p):
    a=np.asarray(pickle.load(open(p,"rb")),dtype=np.float32); a[~mask]=np.nan; return a
GENE="CDH1"
srcs=[("Pre-simulation",f"{SM}/before_stripe/{GENE}.pickle"),
      ("Striped observed",f"{SM}/observed_stripe/{GENE}.pickle"),
      ("Imputed p50",f"{SM}/exp1-p50_self_predict_hipt_raw/exp1-p50/cnts-super/{GENE}.pickle"),
      ("Imputed p70",f"{SM}/exp1-p70_self_predict_hipt_raw/exp1-p70/cnts-super/{GENE}.pickle"),
      ("Imputed p90",f"{SM}/exp1-p90_self_predict_hipt_raw/exp1-p90/cnts-super/{GENE}.pickle")]
maps=[(t,L(p)) for t,p in srcs]
# shared color scale from observed 99th pct
obs=maps[1][1]; vmax=np.nanpercentile(obs[np.isfinite(obs)],99)
fig,axes=plt.subplots(1,5,figsize=(17,4.2))
for ax,(t,m) in zip(axes,maps):
    im=ax.imshow(m,cmap="magma",vmin=0,vmax=vmax,interpolation="nearest")
    ax.set_title(t,fontsize=11); ax.axis("off")
fig.suptitle(f"b   {GENE} (representative high-expression gene)",x=0.09,y=1.02,ha="left",fontweight="bold",fontsize=12)
cbar=fig.colorbar(im,ax=axes,fraction=0.012,pad=0.01); cbar.set_label("expression")
plt.savefig(f"{OUT}/FigR3X_panel_b_{GENE}.png",dpi=200,bbox_inches="tight")
print("vmax",round(float(vmax),2),"saved",f"{OUT}/FigR3X_panel_b_{GENE}.png")
PY
