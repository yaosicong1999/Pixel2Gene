#!/bin/bash
#BSUB -J hlc_fig_bg
#BSUB -o hlc_fig_bg.%J.out
#BSUB -e hlc_fig_bg.%J.error
source ~/miniconda3/etc/profile.d/conda.sh
conda activate pixel2gene
cd "${P2G_REPO:?set P2G_REPO to the folder of this repository}/paper/post_xenium_visium_hd"; source ../pythonpath.sh
python - <<'PY'
import numpy as np, pickle, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.font_manager as fm
fm.fontManager.addfont(os.path.expandvars("$HOME/Arial.ttf"))
import matplotlib.pyplot as plt
plt.rcParams['font.family']='Arial'; plt.rcParams['pdf.fonttype']=42; plt.rcParams['ps.fonttype']=42
from PIL import Image; Image.MAX_IMAGE_PIXELS=None

SM=os.path.expandvars("$HOME/data_revision/Xenium-HLC-stripe-multi")
OUT=f"{SM}/stripe_bandcontrast_top50expr"; os.makedirs(f"{OUT}/panel_b_genes",exist_ok=True)
mask=np.array(Image.open(f"{SM}/mask-small-hs.png")); mask=(mask[...,0] if mask.ndim==3 else mask)>0
top=[g.strip() for g in open(f"{SM}/top50_by_presim_expression.txt")][:8]
print("genes:",top)
conds=[("Pre-simulation","before_stripe"),("Striped observed","observed_stripe"),
       ("Imputed p50","exp1-p50_self_predict_hipt_raw/exp1-p50/cnts-super"),
       ("Imputed p70","exp1-p70_self_predict_hipt_raw/exp1-p70/cnts-super"),
       ("Imputed p90","exp1-p90_self_predict_hipt_raw/exp1-p90/cnts-super")]
def L(g,sub):
    p=f"{SM}/{sub}/{g}.pickle"
    if not os.path.exists(p): return None
    a=np.asarray(pickle.load(open(p,"rb")),dtype=np.float32); a[~mask]=np.nan; return a

# ---- grid: rows=genes, cols=conditions ----
fig,axes=plt.subplots(len(top),5,figsize=(15,3.0*len(top)))
for r,g in enumerate(top):
    maps=[L(g,sub) for _,sub in conds]
    obs=maps[1]; vmax=np.nanpercentile(obs[np.isfinite(obs)],99) if obs is not None else 1
    for c,(ttl,M) in enumerate(zip([t for t,_ in conds],maps)):
        ax=axes[r,c]
        if M is not None: ax.imshow(M,cmap="magma",vmin=0,vmax=vmax,interpolation="nearest")
        ax.axis("off")
        if r==0: ax.set_title(ttl,fontsize=11)
        if c==0: ax.text(-0.08,0.5,g,transform=ax.transAxes,rotation=90,va="center",ha="center",fontsize=12,fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUT}/FigR3X_panel_b_grid.png",dpi=150,bbox_inches="tight"); plt.close()

# ---- individual per-gene rows ----
for g in top:
    maps=[L(g,sub) for _,sub in conds]
    obs=maps[1]; vmax=np.nanpercentile(obs[np.isfinite(obs)],99) if obs is not None else 1
    fig,axes=plt.subplots(1,5,figsize=(17,4.2))
    for ax,(ttl,_),M in zip(axes,conds,maps):
        if M is not None: im=ax.imshow(M,cmap="magma",vmin=0,vmax=vmax,interpolation="nearest")
        ax.set_title(ttl,fontsize=11); ax.axis("off")
    fig.suptitle(f"b   {g}",x=0.09,y=1.02,ha="left",fontweight="bold",fontsize=12)
    plt.savefig(f"{OUT}/panel_b_genes/FigR3X_panel_b_{g}.png",dpi=170,bbox_inches="tight"); plt.close()
print("saved grid + 8 individual gene panels ->",f"{OUT}/panel_b_genes/")
PY
