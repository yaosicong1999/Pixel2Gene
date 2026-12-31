# 2. Load our trained models

The same result as part 1 without training: the 10 fold models of CRC-P2-D are in release v2.1. Preprocessing is still
needed, because the models read the features of the H&E image.

After the [setup](README.md#setup), on a GPU node:

```bash
BASE=https://github.com/yaosicong1999/Pixel2Gene/releases/download/v2.1
mkdir -p models && curl -L $BASE/pixel2gene_v2.1_models_visiumhd.tar | tar -xf - -C models

bash demo/preprocess.sh
WEIGHTS_DIR=$PWD/models/visiumhd/CRC-P2-downsampled/in_sample/qc_train_hipt/ bash demo/train.sh   # copies the models, trains nothing
bash demo/predict.sh
```

`demo/train.sh` prints `model loaded from ...` for each fold, and `in_sample/source.txt` records it. The outputs are those of
[part 1](1_train.md#what-you-get).

## If it stops with "fold masks differ from the source run"

Each model must only be tested where it was not trained, so `demo/train.sh` first checks that your folds are the ones our
models were trained with. On another machine the tissue mask can differ in a few superpixels, and the folds with it. Then use
our folds, which come with the models, and run `demo/train.sh` again:

```bash
cp models/visiumhd/CRC-P2-downsampled/preprocess/mask-small-qc_{train,test}_fold_*.png $D/preprocess/
```

Do not skip the check with `VERIFY_FOLDS=0`: the out-of-fold predictions would then include locations a model was trained on.

## Our models on another section

To predict a different sample with these models, see `../demo/README.md`, Cross-sample (`MODE=cross_sample`). The folds do not
matter there, because the models never saw that sample.

Next: [4. Baselines](4_baselines.md).
