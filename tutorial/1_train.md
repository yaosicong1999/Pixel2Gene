# 1. Train from scratch

After the [setup](README.md#setup), on a GPU node:

```bash
bash run_pixel2gene.sh
```

or step by step:

```bash
bash demo/preprocess.sh     # masks, HIPT features, QC, training genes, 10 spatial folds
bash demo/train.sh          # 10 fold models, one after the other
bash demo/predict.sh        # each model predicts the whole section; then the 10 maps are averaged
```

On LSF, the folds run in parallel: `bash demo/submit_lsf.sh`.

To try one fold first: `FOLDS=0 bash demo/train.sh`. A run that stops can be started again with the same command; finished
folds are skipped.

## What you get

```
tutorial/CRC-P2-D/
  preprocess/                              masks, features, gene-names.txt (training genes), folds, logs/
  in_sample/
    qc_train_hipt/qc_fold_<k>/             the 10 models (states/00/model.pt)
    qc_predict_hipt/qc/cnts-super/         the prediction: one map per gene, <gene>.pickle
    qc_predict_hipt/qc/oof/                predictions of each location by the model that did not train on it
    logs/
```

Look at one gene (rows and columns are 8 µm superpixels):

```bash
python - <<'PY'
import pickle
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
gene = 'EPCAM'
with open(f'tutorial/CRC-P2-D/in_sample/qc_predict_hipt/qc/cnts-super/{gene}.pickle', 'rb') as f:
    x = pickle.load(f).astype('float32')
print(gene, x.shape)
plt.imshow(x, cmap='turbo'); plt.title(gene); plt.colorbar()
plt.savefig(f'tutorial/CRC-P2-D/{gene}.png', dpi=200)
PY
```

Any gene in `qc_predict_hipt/qc/predict-gene-names.txt` works.

Next: [3. UNI and Virchow2](3_uni_virchow2.md) or [4. Baselines](4_baselines.md).
