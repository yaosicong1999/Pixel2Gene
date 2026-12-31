# 4. Baselines

Simpler ways to fill in the same downsampled counts. They need the folder `preprocess/` of part 1 or 2 and no GPU:

```bash
PREP=$D/preprocess OUT_ROOT=$D/baselines bash paper/baselines/run_baselines.sh
```

| method | what it does | settings | output in `$D/baselines/` |
|---|---|---|---|
| Gaussian | smooths the counts in space | sigma 8, 16, 32 µm | `run_gaussian_<sigma>um/` |
| spatial kNN | mean of the k nearest bins | k = 9, 25, 49 | `run_spatialknn_k<k>/` |
| histology kNN | mean of the k bins with the most similar HIPT features | k = 10, 50, 100 | `run_histknn_k<k>/` |
| constant | the gene's mean everywhere | | `run_constant/` |

Each folder has `cnts-super/<gene>.pickle`, the format of Pixel2Gene's predictions. A finished setting is skipped when you run
the command again. Histology kNN needs the most memory, about 65 GB with 3,000 genes; leave it out with
`METHODS="gaussian spatialknn constant"`.

Sprod is available with `METHODS=sprod`, but needs its own installation and about a day and 200 GB on this section
(`../paper/baselines/README.md`).

Next: [5. Evaluation](5_evaluation.md).
