# 3. UNI and Virchow2 features

Pixel2Gene can read the features of another image encoder. `ENCODER` selects it: `hipt` (default), `uni` or `virchow2`.
Masks, genes and folds stay the same, so the encoders can be compared directly.

Both weights are gated: request access on Hugging Face, then download them as described in `../weights/README.md`. Mind their
licenses. We do not distribute models trained on these features, so this part trains.

`demo/preprocess.sh` must have finished once (part 1 or 2). Then, on a GPU node:

```bash
for E in uni virchow2; do
  ONLY_FEATURES=1 ENCODER=$E bash demo/preprocess.sh    # adds this encoder's features, nothing else
  ENCODER=$E bash demo/train.sh
  ENCODER=$E bash demo/predict.sh
done
```

The results are next to those of HIPT:

```
tutorial/CRC-P2-D/in_sample/
  qc_train_uni/       qc_predict_uni/qc/
  qc_train_virchow2/  qc_predict_virchow2/qc/
```

Next: [4. Baselines](4_baselines.md).
