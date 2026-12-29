# HistoSweep (vendored)

The tissue mask step of the pipeline (`preprocess_get_mask_hs.py`) runs HistoSweep from this folder.

**Citation:** Schroeder et al., "HistoSweep enables cellular-resolution tissue quality control for gigapixel images in
digital pathology and spatial omics", bioRxiv 2026, doi:10.64898/2026.01.30.702675.

| | |
|---|---|
| Upstream repository | to confirm (not recorded in any local copy) |
| License | to confirm (no license file in any local copy) |
| Upstream commit | to confirm |
| Vendored | 2025-05-14, from `pixel2gene_dev/HistoSweep/` (file dates 2025-05-14) |

## Local changes

- `textureAnalysis.py`: `run_texture_analysis` takes `random_state` (default 45, the value that was hard-coded) and
  `n_init` (default 1) for its GaussianMixture. The pipeline passes `SEED_HISTOSWEEP_GMM` from `repro_config.sh`
  (2026-11-16, commit 9b33507). The other files are unchanged.

## Removed (2026-11-25)

These files were not used by the pipeline. They are in tag `pre-cleanup-r2` and in `pixel2gene_dev/HistoSweep/`.
- `image.py`, `preprocess.py`, `rescale.py`: the pipeline runs the repository's own versions of these scripts.
- `utils.py`: never loaded. `preprocess_get_mask_hs.py` appends this folder to `sys.path` after its own folder, so
  `from utils import ...` in these modules resolves to the repository's `utils.py`.
- `Run_HistoSweep.html`: an exported example notebook.

## How it is called

`preprocess_get_mask_hs.py` appends this folder to `sys.path` and imports `computeMetrics`, `densityFiltering`,
`textureAnalysis`, `ratioFiltering`, `generateMask`, `saveParameters` and `additionalPlots`.
