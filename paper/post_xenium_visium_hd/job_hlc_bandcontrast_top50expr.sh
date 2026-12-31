#!/bin/bash
#BSUB -J hlc_bc_top50e
#BSUB -o hlc_bc_top50e.%J.out
#BSUB -e hlc_bc_top50e.%J.error
source ~/miniconda3/etc/profile.d/conda.sh
conda activate pixel2gene
cd "${P2G_REPO:?set P2G_REPO to the folder of this repository}/paper/post_xenium_visium_hd"; source ../pythonpath.sh
SM=$HOME/data_revision/Xenium-HLC-stripe-multi

# 1) rank prediction-panel genes by mean PRE-SIMULATION expression -> top 50
python - <<'PY'
import numpy as np, pickle, os
from PIL import Image
Image.MAX_IMAGE_PIXELS=None
SM=os.path.expandvars("$HOME/data_revision/Xenium-HLC-stripe-multi")
panel=[g.strip() for g in open(f"{SM}/exp1-p90_self_predict_hipt_raw/exp1-p90/predict-gene-names.txt") if g.strip()]
mask=np.array(Image.open(f"{SM}/mask-small-hs.png")); mask=(mask[...,0] if mask.ndim==3 else mask)>0
means={}
for g in panel:
    tp=f"{SM}/before_stripe/{g}.pickle"
    if os.path.exists(tp):
        M=np.asarray(pickle.load(open(tp,"rb")),dtype=np.float32)
        v=M[mask & np.isfinite(M)]
        if len(v): means[g]=float(v.mean())
ranked=sorted(means, key=lambda g:means[g], reverse=True)
top50=ranked[:50]
with open(f"{SM}/top50_by_presim_expression.txt","w") as f:
    f.write("\n".join(top50)+"\n")
print("top 10 by pre-sim mean expr:", [(g,round(means[g],2)) for g in top50[:10]])
print("wrote top50_by_presim_expression.txt")
PY

# 2) band-contrast on the explicit top-50-by-expression genes
python revision_claude_stripe_bandcontrast.py \
    --truth_dir ${SM}/before_stripe/ \
    --observed_dir ${SM}/observed_stripe/ \
    --pred_root ${SM}/ \
    --percentiles 50 70 90 \
    --emb_type hipt_raw \
    --gene_names_file ${SM}/top50_by_presim_expression.txt \
    --n_top 50 \
    --mask ${SM}/mask-small-hs.png \
    --locs ${SM}/locs.tsv \
    --stripe_frac 0.08 --stripe_phase 0 --axis x \
    --out_dir ${SM}/stripe_bandcontrast_top50expr/

# 3) sanity check: observed contrast sign + truth baseline
python - <<'PY'
import os
import pandas as pd
SM=os.path.expandvars("$HOME/data_revision/Xenium-HLC-stripe-multi")
df=pd.read_csv(f"{SM}/stripe_bandcontrast_top50expr/band_contrast_per_gene.csv")
obs=df[df.source=="observed"].contrast.dropna()
tru=df[df.source=="truth"].contrast.dropna()
print(f"SANITY: observed contrast: n={len(obs)} positive={(obs>0).sum()} "
      f"min={obs.min():.3f} median={obs.median():.3f}")
print(f"SANITY: truth contrast: median={tru.median():.4f} mean={tru.mean():.4f} "
      f"|>0.05|={(tru.abs()>0.05).sum()}/{len(tru)}")
PY
