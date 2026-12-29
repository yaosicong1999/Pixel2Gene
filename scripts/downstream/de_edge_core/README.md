# de_edge_core — LUAD P11 edge vs core DE on the retrained prediction (R1 #2)

Reruns every number of the response to Reviewer 1, comment 2 on the **retrained** Pixel2Gene prediction of
LUAD P11, holding everything else fixed, and reports old and new side by side.

## What is fixed (read only, from the old runs)
| input | path |
|---|---|
| edge / core masks | `/project/pixel2gene/fuduan_data/P11_Tumor_detection/{edge_mask_raw,core_mask}.png` |
| measured counts, superpixel set | `/project/pixel2gene/fuduan_data/P11_full/cnts.parquet`; old cache `ACTIVE/de_null/cache/Xo.npy` |
| 1,000 genes (order) | `ACTIVE/de_null/cache/meta.json` |
| binomial half A (T3 reliability) | `de_key_tests/cache/Xo_half_A_p0.5_s0.npy` |
| random partitions | stored GRF labels ℓ = 27 / 32 / 64, seeds 0–1999 (`ACTIVE/de_null/null_grf_ell*`, `de_key_tests/phase2/P11/null_grf_ell*`); 500 stored unit-label permutations |
| pipeline code | `legacy/` = verbatim copies of `de_null/`, `de_pilot/common.py`, `de_key_tests/` (branches r2/de_null … r2/de_T2_calibration) |

Only the enhanced matrix changes: `DE_PRED` (default
`/project/pixel2gene/data_revision2/xenium/LUAD_P11_full/cross_sample/from_LUAD_P11/qc_predict_hipt/qc`),
sampled at the same superpixels. The old enhanced matrix was
`fuduan_data/P11_full/P11_predict_hipt_raw/filter_he_qc` (full section predicted by the model trained on P11).

## Steps (`run_de_edge_core.sh`, run from `scripts/`)
1. `STEP=check` — no job; prints the config, the P11 prediction folders found, grid shapes, gene coverage,
   partition counts (2,000 per ℓ) and the old task folders. Submit only if it ends with `ALL OK`.
2. default — submits `prep` (new enhanced cache + per-gene Pearson old vs new enhanced), a job array with one
   task per stored label file (task 1 = real partition + 500 unit-label permutations), and `summary`.
   1 core per job, BLAS threads = 1, 24 GB, at most 20 array tasks at once.
3. `STEP=summary` — resubmits only the summary.

Every task recomputes the measured results too and compares them with the old task file of the same name
(`maxdiff_*` in the task npz, `tasks/real_check.json`): they must be 0, since the measured data, partitions and
code are unchanged. `summary` runs the same summary code on the OLD and the NEW task files, so the `old` column
must reproduce the letter numbers (`letter` column) before the `new` column is trusted.

## Outputs (`/project/pixel2gene/data_revision2/downstream/de_edge_core/`)
- `cache/` new `Xe.npy`, `meta.json`, `old_vs_new_enhanced_per_gene.tsv`
- `tasks/` per-partition float64 log2FC / q (measured, enhanced, halves), same format as de_key_tests
- `results/old_vs_new.tsv` (key, letter, old, new), `old_vs_new.json`, T2 per gene, held-out calibration counts, T3 null
- `logs/`

Local test: synthetic data end to end (prep → 10 tasks → summary); measured results identical to the "old" run (max diff 0).

## LUAD P24 (Supplementary Fig. 6): `DE_SAMPLE=P24`
Same analysis for P24. Old run: `de_key_tests/phase2/P24` (enhanced = `fuduan_data/P24/exp1_P24_predict_hipt_raw/exp1`,
the P24 model's own prediction). New enhanced: `xenium/LUAD_P24_full/in_sample/qc_predict_hipt/qc` (same P24 -> P24
design; same grid 1072 x 2992 as `P24_Tumor_detection`). Fixed, read only: `de_key_tests/cache_P24` (genes, Xo, half A),
the 500 unit permutations and the 500 stored GRF labels at ell 26 (`calibration/ell_star.json`).
The GRF null is topped up to 2,000 like P11: tasks `GEN:26:<s0>:<s1>` generate seeds 500..1999 with the unchanged
generator (`de_null_run.grf_labels`, `default_rng(seed)`, as `kt_task2.py --mode grf`) into `OUT/null_grf_ell26/`;
`check` regenerates stored seeds 0-2 and requires them bit-identical. Output `downstream/de_edge_core_P24/`;
`results/old_vs_new.tsv` has `old` (500), `new_oldseeds` (new prediction, same 500 partitions) and `new` (2,000).
Local test (synthetic, old run produced with the unchanged kt_task2.py): measured max diff 0 vs old for real,
unit shuffle and GRF tasks; regenerated labels identical.
