#!/bin/bash
#BSUB -J hlc_fig_b50
#BSUB -o hlc_fig_b50.%J.out
#BSUB -e hlc_fig_b50.%J.error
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
OUT=f"{SM}/stripe_bandcontrast_top50expr/panel_b_genes"; os.makedirs(OUT,exist_ok=True)
mask=np.array(Image.open(f"{SM}/mask-small-hs.png")); mask=(mask[...,0] if mask.ndim==3 else mask)>0
genes=[g.strip() for g in open(f"{SM}/top50_by_presim_expression.txt") if g.strip()][:50]
conds=[("Pre-simulation","before_stripe"),("Striped observed","observed_stripe"),
       ("Imputed p50","exp1-p50_self_predict_hipt_raw/exp1-p50/cnts-super"),
       ("Imputed p70","exp1-p70_self_predict_hipt_raw/exp1-p70/cnts-super"),
       ("Imputed p90","exp1-p90_self_predict_hipt_raw/exp1-p90/cnts-super")]
def L(g,sub):
    p=f"{SM}/{sub}/{g}.pickle"
    if not os.path.exists(p): return None
    a=np.asarray(pickle.load(open(p,"rb")),dtype=np.float32); a[~mask]=np.nan; return a
done=0
for rank,g in enumerate(genes,1):
    maps=[L(g,sub) for _,sub in conds]
    obs=maps[1]
    if obs is None: continue
    vmax=np.nanpercentile(obs[np.isfinite(obs)],99); vmax=vmax if vmax>0 else 1
    fig,axes=plt.subplots(1,5,figsize=(17,4.2))
    for ax,(ttl,_),M in zip(axes,conds,maps):
        if M is not None: ax.imshow(M,cmap="magma",vmin=0,vmax=vmax,interpolation="nearest")
        ax.set_title(ttl,fontsize=11); ax.axis("off")
    fig.suptitle(f"b   {g}  (rank {rank}/50 by pre-sim expression)",x=0.09,y=1.02,ha="left",fontweight="bold",fontsize=12)
    plt.savefig(f"{OUT}/b_{rank:02d}_{g}.png",dpi=150,bbox_inches="tight"); plt.close()
    done+=1
print(f"saved {done} per-gene panels -> {OUT}")
PY
