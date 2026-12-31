#!/bin/bash
#BSUB -J hlc_bandcontrast
#BSUB -o hlc_bandcontrast.%J.out
#BSUB -e hlc_bandcontrast.%J.error
source ~/miniconda3/etc/profile.d/conda.sh
conda activate pixel2gene
cd "${P2G_REPO:?set P2G_REPO to the folder of this repository}/paper/post_xenium_visium_hd"; source ../pythonpath.sh
SM=$HOME/data_revision/Xenium-HLC-stripe-multi
python revision_claude_stripe_bandcontrast.py \
    --truth_dir ${SM}/before_stripe/ \
    --observed_dir ${SM}/observed_stripe/ \
    --pred_root ${SM}/ \
    --percentiles 50 70 90 \
    --emb_type hipt_raw \
    --gene_names_file ${SM}/exp1-p90_self_predict_hipt_raw/exp1-p90/predict-gene-names.txt \
    --n_top 50 \
    --mask ${SM}/mask-small-hs.png \
    --locs ${SM}/locs.tsv \
    --stripe_frac 0.08 --stripe_phase 0 --axis x \
    --out_dir ${SM}/stripe_bandcontrast_top50/
