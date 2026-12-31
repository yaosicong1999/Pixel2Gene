# demo/: run Pixel2Gene on your own data

Everything needed to run Pixel2Gene on a new dataset is in `demo/`. Each dataset is handled the same way:
one data folder, one copy of `demo/config.sh`, one command.

| file | what it does |
|---|---|
| `config.sh` | the template: all settings of one dataset (dataset folder `DATA`, ST_TECH / UMI percentile, encoder, epochs, folds, conda env, logs, LSF). Copy it for each dataset; do not edit the scripts |
| `paths.sh` | the folders of a run (`preprocess/`, `in_sample/`, `cross_sample/from_<SOURCE>/`), derived from `DATA` and `MODE`; sourced by every script |
| `preprocess.sh` | preprocessing on this GPU node: input copies, decoder check, tissue masks, HIPT features (+ `ENCODER`'s), UMI, QC clusters and mask, genes, folds. `ONLY_FEATURES=1` adds one encoder's features to an existing `S` |
| `train.sh` | trains the fold models in `FOLDS` on this GPU node; skips folds whose model exists |
| `predict.sh` | predicts with each fold model, then combines when all `N_FOLDS` folds are predicted (`COMBINE=0` to skip); skips folds already predicted |
| `submit_lsf.sh` | submits preprocess, train and predict per fold, and the combine, as chained LSF jobs; `STEPS="train predict"` submits only those steps; `uncertainty` in `STEPS` adds step 4 |
| `uncertainty.py` | step 4 (optional, CPU): per-location uncertainty of the predictions; `../uncertainty_quantification/README.md` |
| `../run_pixel2gene.sh` | runs the three step scripts in order on this GPU node, or `--lsf` to call `submit_lsf.sh` |

Every script reads `CONFIG` (default `demo/config.sh`); `FOLDS` and `ENCODER` can be set on the command line.
Logs: preprocessing in `preprocess/logs/`, every other step in `<mode>/logs/` (see Outputs).

Before the first run, install the environment (`../README.md`, Install) and check it with `python core/check_env.py`.
Run all commands below from the repository root.

## Step 1. Data folder

Make one folder per dataset. Only `inputs/` and `config.sh` are yours; the scripts create the rest:

```
<DATA>/
  inputs/           what you provide (below); never changed by the pipeline
  config.sh         your copy of demo/config.sh (step 2)
  preprocess/       S: input copies, features, masks, folds, QC clusters, genes (shared by both modes)
  in_sample/        models trained on this sample, their predictions and uncertainty
  cross_sample/
    from_<SOURCE>/  another sample's models (loaded here), their predictions of this sample, uncertainty
```

### What goes into `inputs/`

`cnts.parquet`, plus the image, the spot coordinates and the spot radius, each **either** at 0.5 µm per pixel
(option A) **or** at the raw resolution with the raw pixel size (option B). Options can be mixed per file; a file at
0.5 µm/px is used when present, otherwise it is made from its raw version in `preprocess/`.

| content | option A: at 0.5 µm/px | option B: raw resolution |
|---|---|---|
| counts (always) | `cnts.parquet` | `cnts.parquet` |
| H&E image | `he.jpg` | `he-raw.jpg` |
| spot centres | `locs.tsv`, in pixels of `he.jpg` | `locs-raw.tsv`, in pixels of `he-raw.jpg` |
| spot radius | `radius.txt`, in pixels of `he.jpg` | `radius-raw.txt`, in pixels of `he-raw.jpg` |
| pixel size | (not needed) | `pixel-size-raw.txt`: µm per pixel of `he-raw.jpg`, one number |

Formats:

- `cnts.parquet`: raw counts (not normalized), one row per spot (bin or cell), one column per gene. The row index is
  the spot id; no other columns (no coordinates, no control probes such as `NegControl*` or `BLANK*`).
- `locs.tsv` / `locs-raw.tsv`: tab-separated, first column the spot id (the same ids, in the same order, as
  `cnts.parquet`), then columns `x` (pixel column) and `y` (pixel row) of the spot centre.
- `radius.txt` / `radius-raw.txt`: one positive integer, the radius of one spot in pixels. It sets how many 8 µm
  superpixels a spot covers in training: the radius is divided by 16 (px per superpixel) and every superpixel whose
  centre lies within that distance of the spot's superpixel is used (`get_disk_mask` in `core/image.py`).

  | `radius.txt` (px at 0.5 µm/px) | radius in µm | superpixels per spot |
  |---|---|---|
  | 1 to 15 | 0.5 to 7.5 | 1 (its own) |
  | 16 to 22 | 8 to 11 | 5 (plus the 4 direct neighbours) |
  | 23 to 31 | 11.5 to 15.5 | 9 (3 x 3) |

  Use 8 (4 µm, i.e. an 8 µm diameter) for Visium HD 8 µm bins, Xenium / CosMx counts binned to 8 µm, and single
  cells: each spot then covers exactly one superpixel. 0 is not accepted, even where it would give the same result
  (old Xenium folders often have `radius-raw.txt` = 0: put `radius.txt` = 8 next to the raw files instead; a
  `radius.txt` is used as it is and is not rescaled).
- `he.jpg`: RGB, at exactly 0.5 µm per pixel (a 16-px superpixel is 8 µm). Pipelines that write `he.jpg` after
  rescaling also pad it to a multiple of 256 px; option B does this for you.
- `pixel-size-raw.txt`: e.g. `0.2737850787132101` for a Xenium H&E.

What option B does in `preprocess/` (as `core/rescale.py` and `core/preprocess.py` of the original pipeline):
`he-raw.jpg` is rescaled to 0.5 µm/px (`he-scaled.jpg`) and padded on the right and bottom to a multiple of 256 px
(`he.jpg`; the padding does not move the coordinates); `locs-raw.tsv` and `radius-raw.txt` are rescaled by the same
factor and rounded (`locs.tsv`, `radius.txt`). A radius that rounds to 0 fails the check below.

Check the inputs before running anything:

```bash
python tools/check_run_inputs.py <DATA>/inputs/
```

It checks that cnts and locs have the same spot ids, that every spot lies inside the image and that the radius is valid
(raw inputs included). The preprocessing runs the same check again on the files at 0.5 µm/px and stops if it fails.

## Step 2. Config

```bash
cp demo/config.sh <DATA>/config.sh
```

Edit only the top block of `<DATA>/config.sh`:

| setting | set to |
|---|---|
| `DATASET` | a short name, used in log and job names |
| `DATA` | `<DATA>/` (with the trailing `/`); `INPUT` and `S` follow from it |
| `ST_TECH`, `UMI_PERCENTILE` | `sequencing` and `30` for Visium HD and other sequencing data; `imaging` and `70` for Xenium and other imaging data |
| `CONDA_SH`, `CONDA_ENV` | your conda setup and environment name |
| `LSF_*` | only if you use `submit_lsf.sh`: your queues, host and memory. Training needs about 120 GB per fold for 3,000 genes on a CRC-P2-sized sample |

Leave the rest at the defaults: 300 epochs, 10 folds, 3,000 + 1,000 training genes, at most 3,000 predicted genes.
Keep `WEIGHTS_DIR` empty. It is only for re-using the fold models of a finished run; when it is set, nothing is trained.

Always start from `demo/config.sh`, not from another dataset's config: a copied config can carry settings of that
run, such as `WEIGHTS_DIR`, that change what the pipeline does.

The same edit from the command line (`[^ ]*` replaces the value and keeps the comment):

```bash
DATA_DIR=<DATA>
sed -i -e "s|^DATASET=[^ ]*|DATASET=mydata|" \
       -e "s|^DATA=[^ ]*|DATA=$DATA_DIR/|" $DATA_DIR/config.sh
diff demo/config.sh $DATA_DIR/config.sh
```

## Step 3. Run

```bash
CONFIG=<DATA>/config.sh bash run_pixel2gene.sh                       # everything on this GPU node
CONFIG=<DATA>/config.sh bash demo/submit_lsf.sh                      # everything as LSF jobs
CONFIG=<DATA>/config.sh STEPS="train predict" bash demo/submit_lsf.sh   # only some steps
CONFIG=<DATA>/config.sh FOLDS=0 bash demo/train.sh                   # debug one fold on a GPU node
```

The step scripts skip work that is already done (fold models, fold predictions), so a failed run can be restarted
with the same command.

Results are identical across runs only on the same machine with the same environment (`../docs/reproducibility.md`, Environment
and reproducibility).

## Step 4. Uncertainty (optional)

```bash
CONFIG=<DATA>/config.sh python demo/uncertainty.py --workers 8                      # on a CPU node, in CONDA_ENV
CONFIG=<DATA>/config.sh STEPS="uncertainty" bash demo/submit_lsf.sh                 # as an LSF job
CONFIG=<DATA>/config.sh STEPS="preprocess train predict uncertainty" bash demo/submit_lsf.sh   # with the pipeline
```

For each gene and retained location (8, 16 and 32 µm), a p-value and a Benjamini–Hochberg adjusted p-value for "the
gene is detected here". It uses the out-of-fold predictions that the combine step saves in `qc_predict_<ENCODER>/qc/oof/`
(see `../uncertainty_quantification/README.md`).

## Step 5. In-sample and cross-sample runs

### Which folders you prepare

Make one dataset folder (step 1: `inputs/` with the four files, and a `config.sh` from step 2) for every sample that is
**predicted** or that you **train** on. The scripts only create `preprocess/`, `in_sample/` and `cross_sample/`
inside a dataset folder; they never create a dataset folder.

| role | needs | why |
|---|---|---|
| target (predicted) sample | its dataset folder, preprocessed (step 3 with `STEPS=preprocess`) | the features are extracted from its H&E; its masks, folds and QC clusters define the units of step 4; step 4 also needs its `cnts.parquet` |
| source sample, trained here | its dataset folder, the in-sample run of step 3 | its fold models: `<source DATA>/in_sample/qc_train_<ENCODER>/` |
| source sample, models only (e.g. released weights, an earlier run) | no dataset folder: only the folder of its 10 fold models | `WEIGHTS_DIR` points to it |

Models belong to the sample they were trained on; predictions belong to the sample they predict. One source can
predict many targets: it is trained once, and each target loads the models into
`<target DATA>/cross_sample/from_<SOURCE>/` (`source.txt` there records where they came from).

### In-sample: train on a sample and predict it (Example A)

```bash
DATA_DIR=<DATA>                                     # inputs/ prepared, config.sh from demo/config.sh
CONFIG=$DATA_DIR/config.sh STEPS="preprocess train predict uncertainty" bash demo/submit_lsf.sh
```

Results in `$DATA_DIR/in_sample/`. To re-use the models of a finished run of the same sample instead of training
(e.g. after moving to this layout), add `WEIGHTS_DIR=<old run>/qc_train_<ENCODER>/`: the train step loads them instead of training, and
first checks that the new fold masks are identical to the old run's (else a model would have trained on its own test
fold; `VERIFY_FOLDS=0` skips the check, do not use it for uncertainty). Run the preprocessing on the same host as the
old run, or the masks may differ.

### Cross-sample: predict a sample with another sample's models (Example B)

```bash
SOURCE_DIR=<source DATA>                            # 1. source: train its models (skip if they already exist)
CONFIG=$SOURCE_DIR/config.sh STEPS="preprocess train" bash demo/submit_lsf.sh

TARGET_DIR=<target DATA>                            # 2. target: preprocessing only
CONFIG=$TARGET_DIR/config.sh STEPS=preprocess bash demo/submit_lsf.sh

CONFIG=$TARGET_DIR/config.sh MODE=cross_sample SOURCE=<label> \
  WEIGHTS_DIR=$SOURCE_DIR/in_sample/qc_train_hipt/ \
  STEPS="train predict uncertainty" bash demo/submit_lsf.sh   # 3. load the source models, predict the target, uncertainty
```

To submit all three at once, give step 3 `AFTER` with the source's train jobs and the target's preprocessing job
(Example B, step B4).

- `SOURCE` is a label for the folder `cross_sample/from_<SOURCE>/`; use platform and sample, e.g. `xenium-CRC-P2`.
- With `WEIGHTS_DIR`, the train step loads the source's fold models instead of training: it places a copy in the
  target's `cross_sample/from_<SOURCE>/qc_train_<ENCODER>/` (CPU, seconds). Nothing is trained on the target.
- The predicted genes are the source's training genes. The combined map is the mean of the source's fold models.
- Uncertainty: the conformal test needs predictions from models that never saw the units. No source model saw the
  target, so every unit uses the combined map (`qc/oof/oof_source.txt` says `mean`), and calibration and test units
  share one predictor. Only genes the target measured are tested (`qc/genes_tested.txt`).
- A target with only an H&E image (no counts) cannot be preprocessed by `preprocess.sh` (the masks need the counts)
  and has no counts to calibrate against; it is not supported yet.

## Example A: in-sample (Xenium CRC-P1)

Goal: train on CRC-P1 and predict CRC-P1, with uncertainty. CRC-P1 is a Xenium sample (8 µm bins,
`ST_TECH=imaging`). Run everything from the repository root.

### A1. Make the dataset folder

```bash
ROOT_DIR=/project/pixel2gene/data_revision2/xenium     # parent folder of the datasets
P1_DIR=$ROOT_DIR/CRC-P1
mkdir -p $P1_DIR/inputs
# put cnts.parquet, locs.tsv, he.jpg and radius.txt of CRC-P1 into $P1_DIR/inputs/ (step 1)
python tools/check_run_inputs.py $P1_DIR/inputs/
cp demo/config.sh $P1_DIR/config.sh
sed -i -e "s|^DATASET=[^ ]*|DATASET=xcrcp1|" -e "s|^DATA=[^ ]*|DATA=$P1_DIR/|" \
       -e "s|^ST_TECH=[^ ]*|ST_TECH=imaging|" -e "s|^UMI_PERCENTILE=[^ ]*|UMI_PERCENTILE=70|" $P1_DIR/config.sh
```

What happens: one folder with the four inputs and its own `config.sh` (job names `xcrcp1`, imaging QC).
`check_run_inputs.py` prints `inputs OK` when the spot ids, coordinates and radius are consistent. Nothing runs yet.
On a small Xenium sample you can lower `LSF_MEM_*` (step 2); the defaults are sized for a 3,000-gene Visium HD sample.

### A2. Run the pipeline

```bash
CONFIG=$P1_DIR/config.sh STEPS="preprocess train predict uncertainty" UQ_ARGS="--plots all" bash demo/submit_lsf.sh
```

What happens (one chain of LSF jobs):

1. `preprocess` (GPU): copies the inputs into `$P1_DIR/preprocess/`, builds the tissue and QC masks, extracts the HIPT
   features, clusters them, selects the training genes and cuts the QC area into 10 spatial folds.
2. `train_0` ... `train_9` (GPU, in parallel as resources allow): fold k trains on the QC area minus fold k.
3. `predict_0` ... `predict_9` (GPU): each fold model predicts the whole CRC-P1 image.
4. `combine` (CPU): averages the 10 maps into the delivered prediction, and saves in `qc/oof/` each retained
   superpixel's prediction by the one model that did not train on it (`oof_source.txt`: `fold`).
5. `uncertainty` (CPU): p-values and detections per gene and location, from those out-of-fold predictions and the
   CRC-P1 counts (with one figure per gene, `--plots all`).

### A3. Result

```
xenium/CRC-P1/
  inputs/  config.sh
  preprocess/                         features, masks, folds, clusters, gene-names.txt, logs/
  in_sample/
    qc_train_hipt/qc_fold_<k>/        the 10 models
    qc_predict_hipt/qc/               cnts-super/ (one map per gene), oof/
    uncertainty_hipt/                 maps_<8|16|32>um/, genes.tsv, summary.tsv, plots/
    logs/                             train, predict, combine, uncertainty
```

Check when everything has finished (prints nothing if every job succeeded):

```bash
grep -L "Successfully completed" $P1_DIR/preprocess/logs/*.out $P1_DIR/in_sample/logs/*.out
```

## Example B: cross-sample (Xenium CRC-P2 -> CRC-P5)

Goal: train models on CRC-P2, use them to predict CRC-P5, and test the CRC-P5 predictions against CRC-P5's own counts.
Nothing is trained on CRC-P5. Both are Xenium samples. Run everything from the repository root.

### B1. Make the two dataset folders

```bash
ROOT_DIR=/project/pixel2gene/data_revision2/xenium     # parent folder of the datasets
P2_DIR=$ROOT_DIR/CRC-P2                                 # source: its models are trained here
P5_DIR=$ROOT_DIR/CRC-P5                                 # target: it is predicted, and its results are kept here
for DATA_DIR in $P2_DIR $P5_DIR; do
  mkdir -p $DATA_DIR/inputs
  # put cnts.parquet, locs.tsv, he.jpg and radius.txt of this sample into $DATA_DIR/inputs/ (step 1)
  python tools/check_run_inputs.py $DATA_DIR/inputs/
  cp demo/config.sh $DATA_DIR/config.sh
  NAME=x$(basename $DATA_DIR | tr -d '-' | tr 'A-Z' 'a-z')                  # xcrcp2, xcrcp5
  sed -i -e "s|^DATASET=[^ ]*|DATASET=$NAME|" -e "s|^DATA=[^ ]*|DATA=$DATA_DIR/|" \
         -e "s|^ST_TECH=[^ ]*|ST_TECH=imaging|" -e "s|^UMI_PERCENTILE=[^ ]*|UMI_PERCENTILE=70|" $DATA_DIR/config.sh
done
```

What happens: two folders, each with its four inputs and its own `config.sh`. Nothing runs yet.

### B2. CRC-P2: train the models

```bash
CONFIG=$P2_DIR/config.sh STEPS="preprocess train" bash demo/submit_lsf.sh | tee p2_jobs.txt
```

What happens:

1. `preprocess` (GPU): features, masks, training genes and 10 spatial folds of CRC-P2, in `$P2_DIR/preprocess/`.
2. `train_0` ... `train_9` (GPU): 10 models, fold k trained on CRC-P2's QC area minus fold k. They are saved in
   `$P2_DIR/in_sample/qc_train_hipt/qc_fold_<k>/`; step B4 reads them from there.

`p2_jobs.txt` keeps the job numbers for step B4.

### B3. CRC-P5: preprocess only (runs at the same time as B2)

```bash
CONFIG=$P5_DIR/config.sh STEPS=preprocess bash demo/submit_lsf.sh | tee p5_jobs.txt
```

What happens: the same preprocessing, into `$P5_DIR/preprocess/`. The CRC-P2 models will read CRC-P5's features from
there; CRC-P5's masks, folds and clusters define the locations tested in B4.

### B4. CRC-P2 -> CRC-P5: load the CRC-P2 models, predict, uncertainty

```bash
P2_TRAIN_JOBS=$(awk '/train job/{printf "%sdone(%s)", (n++ ? " && " : ""), $NF}' p2_jobs.txt)
P5_PREPROCESS_JOB=$(awk '/preprocess job/{print $NF}' p5_jobs.txt)
CONFIG=$P5_DIR/config.sh MODE=cross_sample SOURCE=xenium-CRC-P2 WEIGHTS_DIR=$P2_DIR/in_sample/qc_train_hipt/ \
  AFTER="$P2_TRAIN_JOBS && done($P5_PREPROCESS_JOB)" \
  STEPS="train predict uncertainty" UQ_ARGS="--plots all" bash demo/submit_lsf.sh
```

It uses CRC-P5's config, because the results belong to CRC-P5; `MODE`, `SOURCE` and `WEIGHTS_DIR` say whose models are
used. `AFTER` holds these jobs until the 10 CRC-P2 models and the CRC-P5 preprocessing are done. What happens:

1. `train_0` ... `train_9` (CPU, seconds): load the 10 CRC-P2 models instead of training. Each is placed in
   `$P5_DIR/cross_sample/from_xenium-CRC-P2/qc_train_hipt/`, and its origin recorded in `source.txt` there.
2. `predict_0` ... `predict_9` (GPU): each CRC-P2 model predicts the whole CRC-P5 image, for CRC-P2's training genes.
3. `combine` (CPU): averages the 10 maps into the delivered prediction; `qc/oof/` holds that mean map at CRC-P5's
   retained superpixels (`oof_source.txt`: `mean`). No CRC-P2 model saw CRC-P5, so every location is judged by the
   same predictor.
4. `uncertainty` (CPU): p-values and detections per gene and location against CRC-P5's counts, for the predicted
   genes that CRC-P5 measured (listed in `qc/genes_tested.txt`).

### B5. Result

```
xenium/CRC-P2/
  inputs/  config.sh
  preprocess/
  in_sample/qc_train_hipt/qc_fold_<k>/     the 10 CRC-P2 models
xenium/CRC-P5/
  inputs/  config.sh
  preprocess/                              CRC-P5's features, masks, folds, clusters
  cross_sample/
    from_xenium-CRC-P2/
      source.txt                           where the models came from
      qc_train_hipt/                       the loaded CRC-P2 models
      qc_predict_hipt/qc/                  cnts-super/ (one map per gene), oof/, genes_tested.txt
      uncertainty_hipt/                    maps_<8|16|32>um/, genes.tsv, summary.tsv, plots/
      logs/
```

Check when everything has finished (prints nothing if every job succeeded):

```bash
grep -L "Successfully completed" $P2_DIR/preprocess/logs/*.out $P2_DIR/in_sample/logs/*.out \
     $P5_DIR/preprocess/logs/*.out $P5_DIR/cross_sample/from_xenium-CRC-P2/logs/*.out
```

Another target, e.g. CRC-P1: steps B1 and B3 for it, then B4 with its config. CRC-P2 is not trained again.

## Outputs

| path | content |
|---|---|
| `preprocess/logs/` | preprocessing log |
| `preprocess/gene-names.txt` | this sample's training genes |
| `<mode>/logs/` | train, predict, combine and uncertainty logs; check here first when a job fails |
| `<mode>/qc_train_<ENCODER>/qc_fold_<k>/states/00/model.pt` | the model of fold k (cross_sample: loaded from WEIGHTS_DIR) |
| `<mode>/qc_predict_<ENCODER>/qc/` | the combined super-resolution predictions |
| `<mode>/qc_predict_<ENCODER>/qc/oof/` | predictions at the retained locations (input of step 4) |
| `<mode>/uncertainty_<ENCODER>/` | step 4: p-value maps per gene and scale, detections per gene, summary |

`<mode>` is `in_sample/` or `cross_sample/from_<SOURCE>/`. A config without `DATA` (written before this layout) keeps
everything in `S`, as before, and supports only `MODE=in_sample`.

## Common problems

- Nothing was trained (the train step finished in seconds): `WEIGHTS_DIR` is set. Start again from `demo/config.sh`.
- Wrong scale or misplaced spots: `he.jpg` is not at 0.5 um per pixel, or `locs` are not in its pixel coordinates.
- Training killed for memory: raise `LSF_MEM_TRAIN`, or lower `N_TRAIN_HEG` / `N_TRAIN_HVG`.