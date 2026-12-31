#!/bin/bash
#BSUB -J hlc_tableR3
#BSUB -o hlc_tableR3.%J.out
#BSUB -e hlc_tableR3.%J.error
source ~/miniconda3/etc/profile.d/conda.sh
conda activate pixel2gene
cd "${P2G_REPO:?set P2G_REPO to the folder of this repository}/paper/post_xenium_visium_hd"; source ../pythonpath.sh
python - <<'PY'
import os
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.font_manager as fm
fm.fontManager.addfont(os.path.expandvars("$HOME/Arial.ttf"))
import matplotlib.pyplot as plt
plt.rcParams['font.family']='Arial'; plt.rcParams['pdf.fonttype']=42; plt.rcParams['ps.fonttype']=42
SM=os.path.expandvars("$HOME/data_revision/Xenium-HLC-stripe-multi"); OUT=f"{SM}/stripe_bandcontrast_top50expr"
cols=["Condition","Training superpixels","Median UMI","Mean stripe contrast","Median residual stripe retained"]
rows=[
 ["Pre-simulation reference","— (ground truth)","—","0.010","—"],
 ["Simulated striped measurements","667,470","16","0.416","100%"],
 ["p50","315,033","38","0.184","47.9%"],
 ["p70","189,395","53","0.110","28.7%"],
 ["p90","63,254","92","0.032","8.0%"],
]
pd.DataFrame(rows,columns=cols).to_csv(f"{OUT}/TableR3X.csv",index=False)
fig,ax=plt.subplots(figsize=(11.5,2.4)); ax.axis("off")
tb=ax.table(cellText=rows,colLabels=cols,loc="center",cellLoc="center")
tb.auto_set_font_size(False); tb.set_fontsize(11); tb.scale(1,1.7)
nc=len(cols)
for j in range(nc):
    c=tb[0,j]; c.set_facecolor("#33587a"); c.set_text_props(color="white",fontweight="bold")
for i in range(1,len(rows)+1):
    for j in range(nc):
        c=tb[i,j]; c.set_facecolor("#eef3f8" if i%2 else "white")
        if i==4: c.set_facecolor("#dceaf7"); c.set_text_props(fontweight="bold")
tb.auto_set_column_width(col=list(range(nc)))
plt.savefig(f"{OUT}/TableR3X.png",dpi=240,bbox_inches="tight"); plt.close()
print("saved updated TableR3X ->",OUT)
PY
