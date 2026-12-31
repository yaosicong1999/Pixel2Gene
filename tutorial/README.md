# Tutorial: CRC-P2-D from training to evaluation

One Visium HD section of human colorectal cancer, CRC-P2-D: the counts of CRC-P2 downsampled to a lower depth, so that the
original counts can serve as the truth. The five parts use the same folder and follow each other:

| part | what you do | needs |
|---|---|---|
| [1. Train](1_train.md) | preprocess, train 10 fold models, predict, combine | GPU |
| [2. Load our models](2_load_our_models.md) | the same without training: load the released models | GPU |
| [3. UNI and Virchow2](3_uni_virchow2.md) | train on the features of another encoder | GPU, gated weights |
| [4. Baselines](4_baselines.md) | Gaussian, spatial kNN, histology kNN, constant | part 1 or 2; CPU |
| [5. Evaluation](5_evaluation.md) | score every method against the original counts | part 1 or 2; CPU |

Do **either** part 1 **or** part 2: both write the HIPT models and predictions to the same place, and a fold that exists is
skipped. The quickest way through is 2, 4, 5.

## Setup

Run every command of the tutorial from the repository root.

1. Install the environment (`../README.md`, Install) and set `CONDA_SH` in `demo/config.sh`.
2. Get the HIPT encoder weights (`../weights/README.md`).
3. Download the data:

```bash
BASE=https://github.com/yaosicong1999/Pixel2Gene/releases/download/v2.1
curl -L $BASE/pixel2gene_v2.1_tutorial_CRC-P2-D.tar | tar -xf - -C tutorial
```

```
tutorial/CRC-P2-D/
  inputs/            what Pixel2Gene sees: cnts.parquet (downsampled), he.jpg, locs.tsv, radius.txt
  inputs_original/   the truth, used only in part 5: cnts.parquet (original depth) and locs
```

4. Check it:

```bash
source <your conda>/etc/profile.d/conda.sh && conda activate pixel2gene
python tools/check_run_inputs.py tutorial/CRC-P2-D/inputs/      # ends with "inputs OK"
```

Then set these once per terminal; every part uses them:

```bash
export CONFIG=$PWD/tutorial/config.sh
D=$PWD/tutorial/CRC-P2-D
```

`tutorial/config.sh` holds the settings of this dataset. For your own data, copy `demo/config.sh` instead (`../demo/README.md`).

## Resources

This is a whole section with 3,000 genes. Preprocessing asks for 110 GB of memory and training for 130 GB per fold (settings
`LSF_MEM_*` in `demo/config.sh`). To try the pipeline on something smaller first, use `demo/example/CRC-P2/`.

On an LSF cluster, `bash demo/submit_lsf.sh` submits the steps of parts 1 to 3 as jobs instead of running them here; set your
queues and host in `demo/config.sh` first.

## Data source

CRC-P2 is sample P2 CRC of the [Visium HD human colorectal cancer dataset](https://www.10xgenomics.com/platforms/visium/product-family/dataset-human-crc)
of 10x Genomics, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and described in "High-definition spatial
transcriptomic profiling of immune cell populations in colorectal cancer", Nature Genetics 2025
(https://doi.org/10.1038/s41588-025-02193-3). Changes made here: counts at 8 µm bins in our input format, image rescaled to
0.5 µm per pixel, and for `inputs/` the counts downsampled (`paper/simulation/downsampling.py`).
