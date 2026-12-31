#!/bin/bash
#BSUB -J hlc_fig_cd
#BSUB -o hlc_fig_cd.%J.out
#BSUB -e hlc_fig_cd.%J.error
source ~/miniconda3/etc/profile.d/conda.sh
conda activate pixel2gene
cd "${P2G_REPO:?set P2G_REPO to the folder of this repository}/paper/post_xenium_visium_hd"; source ../pythonpath.sh
python - <<'PY'
import numpy as np, pandas as pd, os
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
SM=os.path.expandvars("$HOME/data_revision/Xenium-HLC-stripe-multi")
OUT=f"{SM}/stripe_bandcontrast_top50expr"
df=pd.read_csv(f"{OUT}/band_contrast_per_gene.csv")
piv=df.pivot_table(index="gene",columns="source",values="contrast")
Ps=[50,70,90]
ret={P:(100*piv[f"imputed_p{P}"]/piv["observed"]).clip(-50,150).dropna().values for P in Ps}

fig,(axc,axd)=plt.subplots(1,2,figsize=(11,4.6))

# panel c: residual stripe retained across top-50 genes
data=[ret[P] for P in Ps]
bp=axc.boxplot(data,positions=range(3),widths=0.55,patch_artist=True,showfliers=False,
               medianprops=dict(color="black",lw=1.5))
for patch in bp["boxes"]: patch.set_facecolor("#A0DBFB"); patch.set_alpha(0.8)
rng=np.random.default_rng(0)
for i,d in enumerate(data):
    axc.scatter(i+rng.normal(0,0.07,len(d)),d,s=14,color="#09769F",alpha=0.55,zorder=3,edgecolor="none")
axc.axhline(100,color="#c0392b",ls="--",lw=1,label="striped observed (100%)")
axc.axhline(0,color="green",ls="--",lw=1,label="pre-simulation (0%)")
axc.set_xticks(range(3)); axc.set_xticklabels([f"p{P}" for P in Ps])
axc.set_ylabel("Residual simulated stripe retained (%)")
axc.set_xlabel("Within-cluster UMI percentile filter")
axc.set_title("c  Residual stripe across top-50 genes",loc="left",fontweight="bold")
axc.legend(fontsize=8,loc="upper right"); axc.grid(True,axis="y",color="#EBEBEB")
for i,P in enumerate(Ps):
    axc.text(i,-18,f"med {np.median(ret[P]):.0f}%",ha="center",fontsize=8)
axc.set_ylim(-25,130)

# panel d: retained training superpixels + median UMI
n=[315033,189395,63254]; medumi=[38,53,92]
bars=axd.bar(range(3),n,width=0.6,color="#8fb8de",edgecolor="black")
axd.set_xticks(range(3)); axd.set_xticklabels([f"p{P}" for P in Ps])
axd.set_ylabel("Retained training superpixels")
axd.set_xlabel("Within-cluster UMI percentile filter")
axd.set_title("d  Training-data trade-off",loc="left",fontweight="bold")
for i,(b,mu,cnt) in enumerate(zip(bars,medumi,n)):
    axd.text(b.get_x()+b.get_width()/2,cnt+6000,f"{cnt:,}",ha="center",fontsize=8)
    axd.text(b.get_x()+b.get_width()/2,cnt/2,f"median\nUMI {mu}",ha="center",va="center",fontsize=8,color="black")
axd.grid(True,axis="y",color="#EBEBEB")
plt.tight_layout()
plt.savefig(f"{OUT}/FigR3X_panels_c_d.png",dpi=220,bbox_inches="tight")
print("median retained %:", {P:round(float(np.median(ret[P])),1) for P in Ps})
print("saved",f"{OUT}/FigR3X_panels_c_d.png")
PY
