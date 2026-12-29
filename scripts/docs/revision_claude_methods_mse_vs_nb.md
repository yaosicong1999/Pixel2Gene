# Supplementary Methods — count model for superpixel expression prediction (Gaussian/MSE vs negative binomial)

Written from the code as run:
`impute_filter_train.py` / `impute_filter_predict.py` (MSE arm) and
`revision_impute_filter_train_nb.py` / `revision_impute_filter_predict_nb.py` (NB arm),
driven by `run_train_kfolds{,_nb}.sh` and `run_predict_kfolds{,_nb}.sh`.

---

## Supplementary Methods

### Shared model and training procedure

Both loss formulations use the same prediction architecture and differ only in
the output activation, the observation model, and the scale on which counts are
represented.

Histology embeddings were extracted at the superpixel resolution, giving a
feature map of shape *H* × *W* × *C*, where each superpixel corresponds to a
16 × 16 block of the original image grid. Spot centres were mapped onto the same
grid and the measured spot radius was divided by the same factor of 16 to obtain
the radius *r* in superpixel units. For each spot, the set of superpixels falling
within a disk of radius *r* centred on the spot, D = {(i, j) : i² + j² ≤ r²}, was
extracted; spots whose disk extended beyond the image boundary were discarded, as
were spots at duplicated coordinates.

Each superpixel embedding **x** was mapped independently to a *G*-dimensional
output by a fully connected network consisting of four hidden blocks of 256 units
(linear layer followed by LeakyReLU with negative slope 0.1) and a linear output
layer with a non-negative activation, giving a per-superpixel prediction
*f*(**x**) ∈ ℝ₊^G. Predictions within a spot's disk were then pooled to the spot
level and compared with the measured spot counts, so that supervision is applied
at the resolution at which counts are observed while the network itself operates
at superpixel resolution.

Models were trained with Adam for 300 epochs with a mini-batch size of
min(128, ⌊n/16⌋) spots, where *n* is the number of training spots, using a single
random initialisation per fold. Training was deterministic (fixed cuDNN and
cuBLAS workspace configuration) and performed on one NVIDIA GPU per fold.

### Gaussian (mean-squared-error) formulation

In the MSE formulation, spot counts were rescaled gene-wise to the unit interval,
ỹ_g = (y_g − min_g)/(max_g − min_g), with the per-gene minimum and maximum taken
over the training spots and retained for inverse transformation at inference. The
output activation was a shifted ELU, ELU(·; α = 0.01) + 0.01, which is bounded
below by zero. Superpixel predictions were pooled by averaging over the disk,

  μ̂_g = (1/|D|) Σ_{(i,j) ∈ D} f_g(**x**_ij),

and the loss was the mean squared error between μ̂ and ỹ, averaged over genes and
over the mini-batch; the root of this quantity was logged as the training RMSE.
The default learning rate was set from the number of training spots as 10⁻⁴
(n < 10⁴), 10⁻⁵ (10⁴ ≤ n < 5 × 10⁵) or 10⁻⁶ (n ≥ 5 × 10⁵).

At inference, per-superpixel predictions were returned to count units by the
inverse of the training transform, divided by the number of superpixels in the
disk,

  ŷ_g(i, j) = [ f_g(**x**_ij) (max_g − min_g) + min_g ] / |D|,

so that the predicted values sum, over any spot-sized disk, to a predicted spot
count.

### Negative binomial formulation

In the NB formulation, counts were used on their raw integer scale with no
rescaling. The output activation was a softplus, ensuring a strictly positive
per-superpixel mean, and superpixel predictions were pooled by summation rather
than averaging, so that the predicted spot mean is the sum of the per-superpixel
means it contains,

  μ_g = Σ_{(i,j) ∈ D} f_g(**x**_ij).

Counts were modelled as negative binomial with a gene-specific dispersion,
y_g ~ NB(μ_g, θ_g), parameterised by total count θ_g and success probability
μ_g/(θ_g + μ_g), which yields E[y_g] = μ_g and
Var[y_g] = μ_g + μ_g²/θ_g. The dispersion was learned as a free parameter per
gene on the log scale, θ_g = exp(ψ_g) with ψ initialised to zero (θ_g = 1), and
optimised jointly with the network weights. The loss was the negative
log-likelihood averaged over genes and over the mini-batch. Root-mean-square
error on the raw count scale and the mean dispersion were logged alongside the
likelihood for monitoring but did not contribute to the objective. The default
learning rate was 10⁻⁵ (n < 10⁴), 5 × 10⁻⁶ (10⁴ ≤ n < 5 × 10⁵) or 10⁻⁶
(n ≥ 5 × 10⁵).

Because the NB mean is on the observed count scale, no inverse transformation is
applied at inference: the per-superpixel network output *f*_g(**x**_ij) is
directly the predicted expected count of gene *g* in that superpixel. Predictions
from the two formulations are therefore expressed in the same units — expected
counts per superpixel — and are directly comparable in all downstream analyses.

In the NB arm, embeddings were standardised feature-wise before training, using
the mean and standard deviation of each embedding dimension computed across all
superpixels of the training image (ignoring non-finite values). These statistics
were stored with the trained model and re-applied unchanged to the embeddings of
any image at prediction time.

### Cross-validation and prediction

Both arms were evaluated under identical ten-fold spatially blocked
cross-validation. Tissue superpixels were partitioned into contiguous 8 × 8
superpixel blocks and blocks were assigned to folds by grouped *k*-fold
splitting, so that all superpixels of a block fall in the same fold and
neighbouring spots cannot be split between training and test sets. Training for
each fold used only spots falling inside that fold's training mask.

At prediction time the trained network was applied to every superpixel of the
target image. Where several initialisations were trained, the latent
representations and the per-gene outputs were combined by taking the element-wise
median across initialisations; in the runs reported here a single initialisation
was trained per fold, so this reduces to the single model. Predictions were
written per gene as 16-bit floating point arrays on the superpixel grid. For
memory reasons, prediction was restricted to the leading genes of the ranked gene
list — to the top 1,000 genes in the experiments reported here, with a hard cap
of 3,000 genes for images larger than 1,500 × 1,500 superpixels.

### Software

All models were implemented in Python 3.8.19 using PyTorch 2.4.1 and PyTorch
Lightning 2.0.8, with NumPy 1.23.5. Matrix multiplication used TensorFloat-32
precision.

---

## Parameter summary (Supplementary Table)

| | Gaussian (MSE) | Negative binomial |
|---|---|---|
| Count scale | per-gene min–max scaled to [0, 1] | raw counts |
| Output activation | ELU(α = 0.01) + 0.01 | softplus |
| Pooling over spot disk | mean | sum |
| Objective | mean squared error | negative binomial NLL |
| Dispersion | — | θ_g = exp(ψ_g), learned per gene, ψ init. 0 |
| Embedding standardisation | none | feature-wise, training-image statistics |
| Learning rate (n < 10⁴ / 10⁴–5 × 10⁵ / ≥ 5 × 10⁵) | 10⁻⁴ / 10⁻⁵ / 10⁻⁶ | 10⁻⁵ / 5 × 10⁻⁶ / 10⁻⁶ |
| Inverse transform at inference | ŷ = [f(max − min) + min] / \|D\| | none (f is the mean) |
| Hidden architecture | 4 × [Linear(256) + LeakyReLU(0.1)] | identical |
| Optimiser / epochs / batch | Adam / 300 / min(128, ⌊n/16⌋) | identical |
| Cross-validation | 10-fold, 8 × 8 superpixel spatial blocks | identical |

---

## Disclosure paragraph — read before submitting

Two settings differ between the arms in addition to the loss itself, and a
reviewer comparing the two implementations will find them. Either disclose them
or re-run one arm with them matched.

1. **Embedding standardisation is applied only in the NB arm.** The MSE arm
   trains and predicts on unstandardised embeddings (the `normalize` function in
   `impute_filter_predict.py` is defined but never called).
2. **Default learning rates differ by a factor of 2–10**, and neither k-fold
   wrapper passes an explicit `--lr`, so each arm uses its own default.

Suggested wording if the comparison is reported as run:

> The two formulations were additionally trained under their respective default
> optimisation settings, which differ in learning rate and in whether embeddings
> were standardised before training; the comparison therefore reflects each
> formulation as tuned rather than an isolated substitution of the loss function.

If an isolated loss comparison is required instead, apply `normalize_embs_only`
in the MSE arm and pass a matched `--lr` to both, then re-run.
