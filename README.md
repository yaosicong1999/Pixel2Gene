# Pixel2Gene unites enhancement and inference in spatial transcriptomics from histology

Pixel2Gene is a deep learning framework that enhances existing spatial gene expression measurements at single-cell
resolution while inferring expression de novo in uncharacterized regions, leveraging co-registered histology images
to enable comprehensive, histology-guided spatial profiling.

## Repository layout

| folder | content |
|---|---|
| `run_pixel2gene.sh` | the whole pipeline in one command |
| `demo/` | settings (`config.sh`), step scripts, example data; start with [`demo/README.md`](demo/README.md) |
| `tutorial/` | [step by step](tutorial/README.md) on a Visium HD section: train, load our models, UNI / Virchow2, baselines, evaluation |
| `core/` | preprocessing, histology features (HIPT, UNI, Virchow2), training, prediction |
| `uncertainty_quantification/` | per-location uncertainty of the predictions |
| `data_formatting/` | Visium HD and Xenium outputs to the input format |
| `env/`, `weights/`, `tools/` | locked environment, encoder weights (how to get them), input check and compute-cost summary |
| `docs/` | method notes; [`docs/reproducibility.md`](docs/reproducibility.md): environment, threads, encoders |
| `paper/` | analyses of the manuscript; [`paper/README.md`](paper/README.md) lists which script made what |

Tag `r1-submission` is the version of the original submission. Release `v2.0` has the same analyses as this version in
an older folder layout (everything under `scripts/`).

## Install

Linux (x86_64) with an NVIDIA GPU (CUDA 12.4). The environment is installed from a lock file, without solving:

```bash
git clone https://github.com/yaosicong1999/Pixel2Gene.git
cd Pixel2Gene
bash env/install_pixel2gene.sh          # creates the conda env "pixel2gene" and checks it (core/check_env.py)
```

Other platforms and the manual route: `docs/reproducibility.md`, Install. Encoder weights (HIPT, UNI, Virchow2):
`weights/README.md`.

## Run on your data

One folder per dataset, with the inputs in `<DATA>/inputs/` (`demo/README.md`, Step 1):

| file | content |
|---|---|
| `cnts.parquet` | raw counts, one row per spot (bin or cell), one column per gene |
| `he-raw.jpg` + `pixel-size-raw.txt` | H&E image and its µm per pixel (or `he.jpg` already at 0.5 µm/px) |
| `locs-raw.tsv` | spot centres in pixels of `he-raw.jpg`: spot id, `x`, `y` (or `locs.tsv` for `he.jpg`) |
| `radius.txt` | spot radius in pixels at 0.5 µm/px; 8 for 8-µm bins and single cells |

```bash
cd Pixel2Gene
python tools/check_run_inputs.py <DATA>/inputs/
cp demo/config.sh <DATA>/config.sh      # set DATA, ST_TECH + UMI_PERCENTILE (sequencing 30 | imaging 70), CONDA_SH
CONFIG=<DATA>/config.sh bash run_pixel2gene.sh          # preprocess, train (10 folds), predict, combine on this GPU node
CONFIG=<DATA>/config.sh bash run_pixel2gene.sh --lsf    # the same as LSF jobs
```

Outputs and options (encoder, cross-sample prediction, per-location uncertainty): `demo/README.md`.

### Example data

`demo/example/CRC-P2/` holds a Xenium CRC section with its config, ready to run. Set `CONDA_SH` in `demo/config.sh`, then:

```bash
CONFIG=demo/example/CRC-P2/config.sh FOLDS=0 bash run_pixel2gene.sh    # one fold: a quick check, no combined maps
CONFIG=demo/example/CRC-P2/config.sh bash run_pixel2gene.sh            # all 10 folds
```

## Trained models

HIPT-based models trained with the final configuration are attached to
[release v2.1](https://github.com/yaosicong1999/Pixel2Gene/releases/tag/v2.1): 35 runs, 10 fold models each.

| file | runs |
|---|---|
| `pixel2gene_v2.1_models_visiumhd.tar` | 8 Visium HD samples |
| `pixel2gene_v2.1_models_xenium.tar` | 13 Xenium samples |
| `pixel2gene_v2.1_models_cosmx_and_ablation.tar` | CosMx HK2844 and HK3039 (600 epochs) and 12 ablation runs |

Each run is `<run>/in_sample/qc_train_hipt/qc_fold_<k>/` (`states/00/model.pt`, `meta.npz`, `model_meta.pkl`,
`train-gene-names.txt`); `<run>/preprocess/` holds the training and test masks of the folds (not included for the two
negative-binomial runs, `loss_nb_vs_mse/`). Models with UNI or Virchow2 features are not included.

To predict your own sample with them, preprocess it, then load the models as another sample's (`demo/README.md`,
Cross-sample). On a GPU node, for the Xenium CRC-P2 models:

```bash
BASE=https://github.com/yaosicong1999/Pixel2Gene/releases/download/v2.1
mkdir -p models && curl -L $BASE/pixel2gene_v2.1_models_xenium.tar | tar -xf - -C models
export CONFIG=<DATA>/config.sh
bash demo/preprocess.sh
export MODE=cross_sample SOURCE=xenium-CRC-P2 WEIGHTS_DIR=$PWD/models/xenium/CRC-P2/in_sample/qc_train_hipt/
bash demo/train.sh && bash demo/predict.sh    # train.sh only copies the models; nothing is trained
```

## Formatting Visium HD and Xenium outputs

`data_formatting/` turns Space Ranger and Xenium outputs into `cnts.parquet`, `he-raw.jpg`, `locs-raw.tsv` and
`pixel-size-raw.txt`. Every script takes the folder of the platform's outputs as its argument. They follow the datasets
of the manuscript; check the cases marked in the comments (image format, cropping, genes to plot) for your own data.

- Visium HD: `python data_formatting/visium_hd/format_visiumHD_data.py <folder>` (`binned_outputs/`, H&E in `extras/`).
- Xenium, in `data_formatting/xenium/`: register the morphology image to the H&E (`keypoints_to_homograph.py`, from
  anchor points in `extras/`), map the transcripts to H&E pixels (`coord_he_alignment.py`), bin them to 8-µm
  superpixels (`bin_superpixel.py`) and write the files (`format_xenium_binned_data.py`).

## License

See [LICENSE](LICENSE). The HIPT encoder weights attached to the release are the work of the Mahmood Lab, under their own
license (`weights/README.md`).
