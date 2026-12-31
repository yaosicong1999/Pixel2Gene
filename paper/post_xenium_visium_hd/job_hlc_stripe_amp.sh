#!/bin/bash
#BSUB -J hlc_stripe_amp
#BSUB -o hlc_stripe_amp.%J.out
#BSUB -e hlc_stripe_amp.%J.error

source ~/miniconda3/etc/profile.d/conda.sh
conda activate pixel2gene

cd "${P2G_REPO:?set P2G_REPO to the folder of this repository}/paper/post_xenium_visium_hd"; source ../pythonpath.sh

SM=$HOME/data_revision/Xenium-HLC-stripe-multi

python revision_claude_stripe_amplitude.py \
    --truth_dir ${SM}/before_stripe/ \
    --pred_root ${SM}/ \
    --percentiles 50 70 90 \
    --emb_type hipt_raw \
    --mask ${SM}/mask-small-hs.png \
    --ref_umi ${SM}/umi_matrix_small.pickle \
    --axis auto \
    --min_period 20 --max_period 120 \
    --out_dir ${SM}/stripe_amplitude/

echo "stripe amplitude done."
