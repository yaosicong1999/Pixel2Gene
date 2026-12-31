# Model weights (not in git)

`core/features/registry.py` reads every feature-extractor weight from this folder (`WEIGHTS_DIR`), or from the folder in
the environment variable `P2G_WEIGHTS`. In a git worktree, link this folder in (`ln -s <main>/weights weights`)
or set `P2G_WEIGHTS`.

```
weights/
  hipt/vit256_small_dino.pth        HIPT ViT-256 (public, DINO)            704,238,867 bytes
  hipt/vit4k_xs_dino.pth            HIPT ViT-4K  (public, DINO)            395,710,078 bytes
  uni/pytorch_model.bin             UNI v1 (gated: MahmoodLab/UNI)       1,213,527,781 bytes
  virchow2/config.json              Virchow2 (gated: paige-ai/Virchow2), the hub snapshot's model card config
  virchow2/model.safetensors                                             2,525,001,112 bytes
```

Getting them:
- HIPT: the public checkpoints of github.com/mahmoodlab/HIPT (`HIPT_4K/Checkpoints/`), also attached unchanged to this
  repository's release v2.1. From the repository root:
  ```bash
  mkdir -p weights/hipt
  for f in vit256_small_dino.pth vit4k_xs_dino.pth; do
    curl -L -o weights/hipt/$f https://github.com/yaosicong1999/Pixel2Gene/releases/download/v2.1/$f
  done
  ```
  License: Apache 2.0 with Commons Clause (they may not be sold), licensor Mahmood Lab;
  text: https://github.com/mahmoodlab/HIPT/blob/master/LICENSE.
- UNI: request access at huggingface.co/MahmoodLab/UNI, then
  `huggingface-cli download MahmoodLab/UNI pytorch_model.bin --local-dir weights/uni`.
- Virchow2: request access at huggingface.co/paige-ai/Virchow2, `huggingface-cli login`, then
  `huggingface-cli download paige-ai/Virchow2 config.json model.safetensors --local-dir weights/virchow2`.
  features/vit_tile.py builds the model from these two files with timm (no network).
