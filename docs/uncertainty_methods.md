# Supplementary Methods: per-location uncertainty of Pixel2Gene predictions

*Draft, 2026-12-14. [X]: supplementary figure and table numbers.*

## Question and test

For a gene g and a location u, Pixel2Gene reports a predicted expression ŷ. We ask whether the data support that the
gene is detected at u, and test, for each gene and location,

  H0: y_u ≤ c,  with c = 0,

where y_u is the measured count at u, i.e. the count of the data Pixel2Gene was trained on. A rejection (a
*detection*) is evidence that the gene would be detected at u at the sequencing depth of the input data. It is not a
statement about expression at greater depth, and its power depends on that depth.

We use UTOPIA's cluster-conditional split-conformal test (Jin et al., 2026; version 0.2.0) with the adaptations
below. A conformal test needs calibration units with both a prediction and a measured count, from a model that did not
see them. Pixel2Gene's spatial cross-validation provides these without additional data.

## Locations and scales

Pixel2Gene predicts on a grid of 8 µm superpixels. Only superpixels retained for training (passing the quality
filter and holding one spot) have a measured count that can be used for calibration, so p-values are computed for
these locations only;
locations removed by the quality filter receive no p-value. At 16 and 32 µm, units are 2 × 2 and 4 × 4 blocks of
superpixels aligned with the grid; a unit's count and prediction are the sums over its retained superpixels.

## Predictions used for calibration and testing

Pixel2Gene splits the retained locations into 10 disjoint test folds made of 8 × 8-superpixel blocks (each about
10% of the retained area). Model k is trained on the retained area minus test fold k (about 90%) and therefore
never sees the locations of test fold k. For every retained superpixel we use the prediction of the model whose
test fold contains it (out-of-fold prediction), saved when the 10 maps are combined. The delivered map is the mean of the 10 models, so at a retained
location 9 of its 10 models trained on that location; the out-of-fold prediction is the version of the prediction
that can be calibrated.

## Calibration and test halves

The 10 test folds are split into two halves, A (test folds 0–4) and B (test folds 5–9). Units of B are tested against calibration
units of A, and units of A against calibration units of B, so that every unit is tested exactly once and never
calibrates its own test. Because the test folds are 8 × 8 blocks and units at most 4 × 4 blocks aligned with them, no unit
spans both halves.

## Clusters, scores and p-values

Units are grouped by histology cluster: the 30 clusters of the HIPT features that Pixel2Gene computes for quality
control (MiniBatchKMeans); a 16 or 32 µm unit takes the most frequent cluster of its superpixels. Within a cluster k,
a calibration unit i scores −ŷ_i if y_i ≤ c and +∞ otherwise, and a test unit u scores −ŷ_u. The p-value is

  p_u = (1 + #{i in calibration half, cluster k : y_i ≤ c and ŷ_i ≥ ŷ_u}) / (n_k + 1),

where n_k is the number of calibration units of the cluster. Calibration units tied with the test unit are counted,
which keeps the p-value valid when predictions tie (predictions are stored in half precision). A cluster with fewer
than max(200, 5% of its units) calibration units is not tested, as in UTOPIA: its units are reported as not tested,
not as non-detections. The clusters are those of Pixel2Gene's quality control and were not chosen for this analysis.
In the benchmark datasets every unit was tested at 8 and 16 µm, and at 32 µm all units of CRC-P2 and 93.1% of those
of the mouse brain (11 of 60 cluster × direction pairs below the minimum).

## Multiple testing

p-values are adjusted by the Benjamini–Hochberg procedure within each gene × scale × direction (A→B, B→A) × cluster,
the scope of UTOPIA's guarantee, and locations with adjusted p ≤ 0.1 are reported as detections. Under
exchangeability of calibration and test units within a cluster, the expected proportion of false detections in each
such family is at most 0.1.

## Differences from UTOPIA

| | UTOPIA 0.2.0 | here |
|---|---|---|
| predictions | from UTOPIA's own model | Pixel2Gene's out-of-fold predictions |
| locations | all measured spots | retained (quality-filtered) superpixels only |
| calibration | nested rectangular folds with a 128 µm boundary | the two halves of Pixel2Gene's spatial folds |
| null | y ≤ 0.05 × max(1, 99.99th percentile), on a normalised scale | y ≤ 0 on the count scale |
| batch-effect tolerance | on by default | off: calibration and test come from the same section and the same model family |
| coarse scales | sums include off-tissue counts | sums over retained superpixels |
| clusters | UTOPIA's histology clusters (15 per scale in our runs) | Pixel2Gene's quality-control clusters (30) |
| ties | not counted (p slightly too small under ties) | counted (conservative) |

## Evaluation

On the downsampled datasets (CRC-P2 and mouse brain), detections were evaluated against (i) the held-out measured
counts of the test half, which is what the method controls: within-cluster FDR = mean false discovery proportion over
calibrated families (gene × scale × direction × cluster), counting families without detections as 0, the false
discovery proportion among the calls made, and power (detected units with held-out count > 0 / units with held-out
count > 0); and (ii) the full-depth counts: false discovery proportion and power (detected units with full-depth
count > 0 / units with full-depth count > 0). CRC-P2 at its original depth, which has no deeper reference, was
evaluated against its held-out counts only. Results: Supplementary Table [X]; detection maps of example genes:
Supplementary Fig. [X].

With UTOPIA's tie rule and its histology clusters (15 per scale), this implementation reproduces UTOPIA 0.2.0 exactly
(identical calls and FDR on both downsampled datasets). With those settings, robustness to the split was assessed on all
126 assignments of the 10 folds to two halves of five, and transfer across space by calibrating on one contiguous half
of the section and testing on the other (benchmark scripts only).

## Software

`uncertainty_quantification/` and `demo/uncertainty.py` in the Pixel2Gene repository: `CONFIG=<config.sh> python
demo/uncertainty.py`. Outputs per gene and scale: maps of p-values and adjusted p-values, detections per gene, and the
evaluation tables above.
