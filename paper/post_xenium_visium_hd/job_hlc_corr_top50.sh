#!/bin/bash
#BSUB -J hlc_corr_top50
#BSUB -o hlc_corr_top50.%J.out
#BSUB -e hlc_corr_top50.%J.error

source ~/miniconda3/etc/profile.d/conda.sh
conda activate pixel2gene

cd "${P2G_REPO:?set P2G_REPO to the folder of this repository}/paper/post_xenium_visium_hd"; source ../pythonpath.sh

SM=$HOME/data_revision/Xenium-HLC-stripe-multi

# raw-count correlation, top 50 genes, p50/p70/p90 predictions vs HLC truth
python revision_claude_corr_truth_vs_pred.py \
    --truth_dir ${SM}/before_stripe/ \
    --pred_root ${SM}/ \
    --percentiles 50 70 90 \
    --emb_type hipt_raw \
    --n_top 50 \
    --mask ${SM}/mask-small-hs.png \
    --spearman \
    --out_dir ${SM}/correlation_before_stripe_top50/

echo "raw-count top50 correlation done."

# relative-abundance correlation, top 50 genes, same comparison
python revision_claude_corr_truth_vs_pred.py \
    --truth_dir ${SM}/before_stripe/ \
    --pred_root ${SM}/ \
    --percentiles 50 70 90 \
    --emb_type hipt_raw \
    --n_top 50 \
    --mask ${SM}/mask-small-hs.png \
    --relabund_pixel \
    --spearman \
    --out_dir ${SM}/correlation_before_stripe_top50_relabund/

echo "relabund top50 correlation done."
