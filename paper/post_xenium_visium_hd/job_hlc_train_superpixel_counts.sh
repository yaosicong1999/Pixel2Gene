#!/bin/bash
#BSUB -J hlc_train_counts
#BSUB -o hlc_train_counts.%J.out
#BSUB -e hlc_train_counts.%J.error

source ~/miniconda3/etc/profile.d/conda.sh
conda activate pixel2gene

cd "${P2G_REPO:?set P2G_REPO to the folder of this repository}/paper/post_xenium_visium_hd"; source ../pythonpath.sh

python - <<'PY'
import os
import numpy as np, pickle, pandas as pd
from PIL import Image
Image.MAX_IMAGE_PIXELS=None

SM=os.path.expandvars("$HOME/data_revision/Xenium-HLC-stripe-multi")
umi = np.asarray(pickle.load(open(f"{SM}/umi_matrix_small.pickle","rb")), dtype=np.float32)  # striped observed UMI/superpixel

rows=[]
for P in [10,30,50,70,90]:
    m = np.array(Image.open(f"{SM}/mask-small-exp1-p{P}.png"))
    m = (m[...,0] if m.ndim==3 else m) > 0
    vals = umi[m & np.isfinite(umi)]
    rows.append(dict(
        percentile=P,
        n_train_superpixels=int(m.sum()),
        counts_per_superpixel_mean=round(float(vals.mean()),2),
        counts_per_superpixel_median=float(np.median(vals)),
        counts_per_superpixel_min=float(vals.min()),
        counts_per_superpixel_p25=float(np.percentile(vals,25)),
        total_counts=int(vals.sum()),
    ))
df=pd.DataFrame(rows)
out=f"{SM}/training_superpixel_counts.csv"
df.to_csv(out,index=False)
print(df.to_string(index=False))
print("saved",out)
PY
echo "done."
