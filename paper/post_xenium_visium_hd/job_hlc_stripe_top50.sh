#!/bin/bash
#BSUB -J hlc_stripe_top50
#BSUB -o hlc_stripe_top50.%J.out
#BSUB -e hlc_stripe_top50.%J.error

source ~/miniconda3/etc/profile.d/conda.sh
conda activate pixel2gene

cd "${P2G_REPO:?set P2G_REPO to the folder of this repository}/paper/post_xenium_visium_hd"; source ../pythonpath.sh

SM=$HOME/data_revision/Xenium-HLC-stripe-multi
GENES=${SM}/exp1-p90_self_predict_hipt_raw/exp1-p90/predict-gene-names.txt
REF=$(ls ${SM}/exp1-p90_self_predict_hipt_raw/exp1-p90/cnts-super/*.pickle | head -1)

# 1) build striped-OBSERVED per-gene maps (100% stripe reference) from stripe-multi cnts
if [ ! -f "${SM}/observed_stripe/ACE2.pickle" ]; then
  python revision_claude_build_true_superpixel_pickles.py \
      --pref ${SM}/ \
      --gene_names_file ${GENES} \
      --out_dir ${SM}/observed_stripe/ \
      --ref_pickle "$REF" \
      --from_locs \
      --mask_file mask-small-hs.png \
      --cnts_file cnts.parquet \
      --locs_file locs.tsv
fi

# 2) stripe amplitude: truth (~0) vs observed (100%) vs imputed p50/p70/p90, top 50 genes
python revision_claude_stripe_amplitude.py \
    --truth_dir ${SM}/before_stripe/ \
    --observed_dir ${SM}/observed_stripe/ \
    --pred_root ${SM}/ \
    --percentiles 50 70 90 \
    --emb_type hipt_raw \
    --n_top 50 \
    --mask ${SM}/mask-small-hs.png \
    --ref_umi ${SM}/umi_matrix_small.pickle \
    --ref_mode ratio \
    --axis auto \
    --min_period 20 --max_period 120 \
    --out_dir ${SM}/stripe_amplitude_top50/

echo "stripe top50 done."
