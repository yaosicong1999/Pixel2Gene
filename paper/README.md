# Analyses of the manuscript

Each folder is one analysis. They were run on our LSF cluster: default arguments and launchers use its folders
(`/project/pixel2gene/...`), so pass your own (`--root`, `--out`, ...) or edit the variables at the top of the launcher.
Run the commands from the repository root. The figure layouts themselves are not included.

| analysis | code | in the paper |
|---|---|---|
| downsampling benchmark: simulated counts, baselines (Gaussian, spatial kNN, histology kNN, Sprod), scores | `simulation/`, `baselines/`, `evaluation/` | Fig. 2; Supplementary Figs. 2–4, 30 |
| quality-filtering ablation: matched-size random selection, stripes and FOVs | `qc_ablation/`; mask: `../core/preprocess_random_matched_mask.py` | Supplementary Figs. 5, 34 |
| post-Xenium Visium HD evaluation | `post_xenium_visium_hd/` | first revision |
| edge–core differential expression, spatial permutation test | `de_edge_core/` | Fig. 4g–i; Supplementary Fig. 9 |
| glomeruli: number and size | `glomeruli/glomeruli_morphometry.py` | Fig. 5b,e; Supplementary Fig. 10 |
| cross-sample prediction against a constant map and a histology-cluster baseline | `cross_sample/` | Supplementary Fig. 28 |
| negative-binomial objective | `../core/revision_impute_filter_{train,predict}_nb.py`; `LOSS=nb` in the config | Supplementary Fig. 35 |
| encoders HIPT, UNI, Virchow2 | `../core/features/`; `ENCODER=` in the config | Supplementary Fig. 29 |
| per-location uncertainty | `../uncertainty_quantification/`, `../demo/uncertainty.py` | Supplementary Fig. 1 |

`shared/` holds modules several analyses import. The launchers set the import path; to run a script by hand, first
`source paper/pythonpath.sh`.

`post_xenium_visium_hd/` keeps the jobs of the first revision as they were run. They need `P2G_REPO` set to the
repository folder and expect the data in `$HOME/data_revision/Xenium-HLC-stripe-multi`. `cross_sample/cross_sample_baselines.py`
and `revision_claude_comparison_metrics.py` are also from the first revision; `cross_sample_eval.py` is the current scoring.

## Models

All models were retrained with the final configuration (300 epochs; 600 for the two CosMx kidney sections). The
exception is the comparison with the pathologists' annotations in CRC and LUAD (Figs. 6a,c and 7a,b, Supplementary
Figs. 16–19), which keeps the clusters and scores of the previous version and its models. The CRC tissue clusters there
were computed with GPU-accelerated k-means (RAPIDS cuML) because of the large number of superpixels.

## Data

The datasets are listed under Data Availability in the manuscript. The LUAD Visium sections and the pathologists'
annotations are not public. The quality-control masks are made by the pipeline from the H&E image and the counts.
