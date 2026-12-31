#!/bin/bash
#BSUB -J hlc_fig_a
#BSUB -o hlc_fig_a.%J.out
#BSUB -e hlc_fig_a.%J.error
source ~/miniconda3/etc/profile.d/conda.sh
conda activate pixel2gene
cd "${P2G_REPO:?set P2G_REPO to the folder of this repository}/paper/post_xenium_visium_hd"; source ../pythonpath.sh
python - <<'PY'
import numpy as np, pandas as pd, pickle, os, glob
import matplotlib; matplotlib.use("Agg")
import matplotlib.font_manager as fm
fm.fontManager.addfont(os.path.expandvars("$HOME/Arial.ttf"))
import matplotlib.pyplot as plt
plt.rcParams['font.family']='Arial'; plt.rcParams['pdf.fonttype']=42; plt.rcParams['ps.fonttype']=42
from PIL import Image; Image.MAX_IMAGE_PIXELS=None

SM=os.path.expandvars("$HOME/data_revision/Xenium-HLC-stripe-multi")
OUT=f"{SM}/stripe_bandcontrast_top50expr"
mask=np.array(Image.open(f"{SM}/mask-small-hs.png")); mask=(mask[...,0] if mask.ndim==3 else mask)>0
H,W=mask.shape

def total(d):
    acc=np.zeros((H,W),np.float32); cnt=np.zeros((H,W),np.float32)
    for p in glob.glob(f"{d}/*.pickle"):
        a=np.asarray(pickle.load(open(p,"rb")),dtype=np.float32)
        fin=np.isfinite(a); acc[fin]+=np.clip(a[fin],0,None); cnt+=fin
    m=np.full((H,W),np.nan,np.float32); ok=(cnt>0)&mask; m[ok]=acc[ok]
    return m
pre=total(f"{SM}/before_stripe"); strp=total(f"{SM}/observed_stripe")

# analytic bands
locs=pd.read_csv(f"{SM}/locs.tsv",sep="\t",index_col=0); x=locs.x.values.astype(float)
cmin,cmax=x.min(),x.max(); w=0.08*(cmax-cmin)
cols=np.arange(W); xrep=16*cols+8
is_high=(np.floor((xrep-cmin)/w).astype(int)%2)==0
# band edges (grid col where flips)
edges=np.where(np.diff(is_high.astype(int))!=0)[0]+0.5

vmax=np.nanpercentile(strp[np.isfinite(strp)],99)
fig=plt.figure(figsize=(15,4.6))
gs=fig.add_gridspec(1,3,width_ratios=[1,1,1.2],wspace=0.25)

for j,(ttl,M) in enumerate([("Pre-simulation total UMI",pre),("Simulated striped total UMI",strp)]):
    ax=fig.add_subplot(gs[0,j]); ax.imshow(M,cmap="magma",vmin=0,vmax=vmax,interpolation="nearest")
    for e in edges: ax.axvline(e,color="cyan",lw=0.4,alpha=0.5)
    ax.set_title(ttl,fontsize=11); ax.axis("off")

# column profiles
ax=fig.add_subplot(gs[0,2])
pp=np.nanmean(np.where(mask,pre,np.nan),axis=0); ps=np.nanmean(np.where(mask,strp,np.nan),axis=0)
ax.plot(pp,color="#2c7fb8",lw=1.3,label="pre-simulation")
ax.plot(ps,color="#c0392b",lw=1.3,label="striped")
# shade low bands
for i in range(len(is_high)-1):
    if not is_high[i]: ax.axvspan(i-0.5,i+0.5,color="gray",alpha=0.10,lw=0)
ax.set_xlabel("tissue x (superpixel column)"); ax.set_ylabel("mean total UMI")
ax.set_title("Column profile (stripe along x)",fontsize=11)
ax.legend(fontsize=8,loc="upper right"); ax.grid(True,color="#EEEEEE")
ax.text(0.02,0.96,"high bands  p = 0.95\nlow bands   p = 0.40\nband width = 8% x-span",
        transform=ax.transAxes,va="top",fontsize=8,
        bbox=dict(boxstyle="round",fc="white",ec="gray",alpha=0.9))
fig.suptitle("a   Controlled stripe simulation (Xenium human lung cancer)",x=0.09,y=1.03,ha="left",fontweight="bold",fontsize=12)
plt.savefig(f"{OUT}/FigR3X_panel_a.png",dpi=220,bbox_inches="tight"); plt.close()
print("bands: width~",round(w/16,1),"px grid; n low-band edges",len(edges))
print("saved",f"{OUT}/FigR3X_panel_a.png")
PY
