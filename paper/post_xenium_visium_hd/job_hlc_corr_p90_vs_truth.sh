#!/bin/bash
#BSUB -J hlc_corr_p90
#BSUB -o hlc_corr_p90.%J.out
#BSUB -e hlc_corr_p90.%J.error

source ~/miniconda3/etc/profile.d/conda.sh
conda activate pixel2gene

cd "${P2G_REPO:?set P2G_REPO to the folder of this repository}/paper/post_xenium_visium_hd"; source ../pythonpath.sh

SM=$HOME/data_revision/Xenium-HLC-stripe-multi

# raw-count correlation (Pearson / log1p / Spearman), p90 prediction vs HLC truth
python revision_claude_corr_truth_vs_pred.py \
    --truth_dir ${SM}/before_stripe/ \
    --pred_root ${SM}/ \
    --percentiles 90 \
    --emb_type hipt_raw \
    --mask ${SM}/mask-small-hs.png \
    --spearman \
    --out_dir ${SM}/correlation_before_stripe/

echo "raw-count correlation done."

# relative-abundance correlation (relabund_pixel), same comparison
python revision_claude_corr_truth_vs_pred.py \
    --truth_dir ${SM}/before_stripe/ \
    --pred_root ${SM}/ \
    --percentiles 90 \
    --emb_type hipt_raw \
    --mask ${SM}/mask-small-hs.png \
    --relabund_pixel \
    --spearman \
    --out_dir ${SM}/correlation_before_stripe_relabund/

echo "relabund correlation done."
