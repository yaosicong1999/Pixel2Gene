#!/bin/bash
#BSUB -J hlc_corr_sens
#BSUB -o hlc_corr_sens.%J.out
#BSUB -e hlc_corr_sens.%J.error
source ~/miniconda3/etc/profile.d/conda.sh
conda activate pixel2gene
cd "${P2G_REPO:?set P2G_REPO to the folder of this repository}/paper/post_xenium_visium_hd"; source ../pythonpath.sh
SM=$HOME/data_revision/Xenium-HLC-stripe-multi
python revision_claude_corr_stripe_sensitivity.py \
    --truth_dir ${SM}/before_stripe/ \
    --observed_dir ${SM}/observed_stripe/ \
    --ref_umi ${SM}/umi_matrix_small.pickle \
    --gene_names_file ${SM}/exp1-p90_self_predict_hipt_raw/exp1-p90/predict-gene-names.txt \
    --n_top 50 \
    --mask ${SM}/mask-small-hs.png \
    --out_dir ${SM}/stripe_corr_sensitivity/
