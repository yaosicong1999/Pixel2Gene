# Pixel2Gene unites enhancement and inference in spatial transcriptomics from histology

Pixel2Gene is a deep learning framework that enhances existing spatial gene expression measurements at single-cell
resolution while inferring expression de novo in uncharacterized regions, leveraging co-registered histology images
to enable comprehensive, histology-guided spatial profiling.

The code is in [`scripts/`](scripts/); [`scripts/README.md`](scripts/README.md) describes the environment, the
layout and where each analysis of the manuscript is. Release `v2.0` is the version of the revised manuscript;
tag `r1-submission` is the version of the original submission.

## Install

Linux (x86_64) with an NVIDIA GPU (CUDA 12.4). The environment is installed from a lock file, without solving:

```bash
git clone https://github.com/yaosicong1999/Pixel2Gene.git
cd Pixel2Gene/scripts
bash env/install_pixel2gene.sh          # creates the conda env "pixel2gene" and checks it (core/check_env.py)
```

Other platforms and the manual route: `scripts/README.md`, Install. Encoder weights (HIPT, UNI, Virchow2):
`scripts/weights/README.md`.

## Run on your data

One folder per dataset, with the inputs in `<DATA>/inputs/` (`scripts/demo/README.md`, Step 1):

| file | content |
|---|---|
| `cnts.parquet` | raw counts, one row per spot (bin or cell), one column per gene |
| `he-raw.jpg` + `pixel-size-raw.txt` | H&E image and its µm per pixel (or `he.jpg` already at 0.5 µm/px) |
| `locs-raw.tsv` | spot centres in pixels of `he-raw.jpg`: spot id, `x`, `y` (or `locs.tsv` for `he.jpg`) |
| `radius.txt` | spot radius in pixels at 0.5 µm/px; 8 for 8-µm bins and single cells |

```bash
cd Pixel2Gene/scripts
python tools/check_run_inputs.py <DATA>/inputs/
cp demo/config.sh <DATA>/config.sh      # set DATA, ST_TECH + UMI_PERCENTILE (sequencing 30 | imaging 70), CONDA_SH
CONFIG=<DATA>/config.sh bash run_pixel2gene.sh          # preprocess, train (10 folds), predict, combine on this GPU node
CONFIG=<DATA>/config.sh bash run_pixel2gene.sh --lsf    # the same as LSF jobs
```

Outputs and options (encoder, cross-sample prediction, per-location uncertainty): `scripts/demo/README.md`.

### Example data

`data/xenium/CRC-P2/` holds a Xenium CRC section in the format of the original submission. To run it:

```bash
D=~/pixel2gene_demo/CRC-P2; mkdir -p $D/inputs
cp data/xenium/CRC-P2/CRC-P2-cnts.parquet        $D/inputs/cnts.parquet
cp data/xenium/CRC-P2/CRC-P2-he-raw.jpg          $D/inputs/he-raw.jpg
cp data/xenium/CRC-P2/CRC-P2-locs-raw.tsv        $D/inputs/locs-raw.tsv
cp data/xenium/CRC-P2/CRC-P2-pixel-size-raw.txt  $D/inputs/pixel-size-raw.txt
echo 8 > $D/inputs/radius.txt                    # 8-µm bins
```
Then set `DATA=$D/`, `ST_TECH=imaging` and `UMI_PERCENTILE=70` in the config, as above.

## Formatting Visium HD and Xenium outputs

`format_visiumHD/` and `format_xenium/` turn Space Ranger and Xenium outputs into `cnts.parquet`, `he-raw.jpg`,
`locs-raw.tsv` and `pixel-size-raw.txt` (set the data folder at the top of each script):

- Visium HD: `python format_visiumHD/format_visiumHD_data.py` (binned outputs in `binned_outputs/`, H&E in `extras/`).
- Xenium: register the morphology image to the H&E (`format_xenium/keypoints_to_homograph.py`, from anchor points in
  `extras/`), map the transcripts to H&E pixels (`coord_he_alignment.py`), bin them to 8-µm superpixels
  (`bin_superpixel.py`) and write the files (`format_xenium_binned_data.py`).

## License

See [LICENSE](LICENSE).
