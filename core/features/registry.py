"""Encoder registry: one entry per histology feature extractor. extract_features.py --encoder <name> dispatches on it.

Every extractor maps features onto the same grid: superpixels of SUPERPIXEL_PX = 16 px of he.jpg, i.e. 8 µm at the
pipeline's 0.5 µm/px. Per superpixel the output is [patch token | tile CLS | mean RGB] for the tiled ViT encoders and
[ViT-4K tokens | ViT-256 tokens | mean RGB] for HIPT, as an (H/16, W/16, C) float32 array (HIPT: a dict of channel lists,
concatenated by impute_by_basic.get_embeddings).

Fields of a 'vit_tile' entry (generic code: features/vit_tile.py, features/tiling.py):
  source           how to build the model: ('timm', architecture, kwargs) with local weights, or ('timm_hub', hub id, kwargs)
  weights          local checkpoint file (timm) or the Hugging Face file name (timm_hub)
  weights_dir      folder of the checkpoint (timm: default, --ckpt_dir overrides; timm_hub: the hub snapshot's
                   config.json and weights, loaded from there with no network)
  gated            whether the weights are gated on Hugging Face (access must be requested, then `huggingface-cli login`)
  transform        the model card's preprocessing: ('torchvision', resize, mean, std) or ('timm_resolved',) =
                   create_transform(**resolve_data_config(model.pretrained_cfg, model=model))
  prefix_tokens    tokens before the patch tokens in forward_features (CLS + registers); patch tokens = [prefix_tokens:]
  patch_px         the model's patch size, in pixels of its input
  input_px         the model's input size
  tile_sp          tile side in superpixels; tile_px = tile_sp * 16 slide pixels, resized to input_px. One patch token
                   is exactly one superpixel: input_px / patch_px == tile_sp (checked)
  offsets          tile origins shifted on the superpixel lattice by (dy, dx) in offsets x offsets; the token and CLS
                   of the tilings are averaged
  model_um_per_px  resolution the model was trained at (for the record); slide_um_per_px * tile_px / input_px = the
                   resolution the model sees
  dims             (token, cls, rgb)
  output           unified output file name; legacy: earlier file names of the same features (read by the loader)
Adding another ViT foundation model = one 'vit_tile' entry (the model must return CLS + patch tokens from
forward_features, after its final norm).

Weights: all under WEIGHTS_DIR = scripts/weights/{hipt,uni,virchow2}/ (not in git; layout in weights/README.md), or the folder in the
environment variable P2G_WEIGHTS."""
import os

SUPERPIXEL_PX = 16
SLIDE_UM_PER_PX = 0.5
WEIGHTS_DIR = os.environ.get('P2G_WEIGHTS') or os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'weights')
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

ENCODERS = {
    'hipt': {
        'method': 'hipt',
        'source': 'HIPT (Chen et al. 2022): ViT-256 small/16 + ViT-4K xs, DINO (computation in features/hipt_extract.py, '
                  'the former extract_features.py, unchanged)',
        'weights': [os.path.join(WEIGHTS_DIR, 'hipt', 'vit256_small_dino.pth'),
                    os.path.join(WEIGHTS_DIR, 'hipt', 'vit4k_xs_dino.pth')],
        'gated': False,
        'transform': 'x / 255, Normalize(mean 0.5, std 0.5) (hipt_model_utils.eval_transforms)',
        'prefix_tokens': 1, 'patch_px': 16, 'input_px': 256, 'tile_px': 4096,
        'shifts': '16: tile origins offset by {0, 64, 128, 192} px in each axis',
        'model_um_per_px': 0.5,
        'dims': {'cls': 192, 'sub': 384, 'rgb': 3},
        'precision': 'fp32 (PyTorch defaults: TF32 off for matmul, on for cuDNN convolutions)',
        'output': 'embeddings-hipt.pickle', 'legacy': ['embeddings-hipt-raw.pickle'],
    },
    'uni': {
        'method': 'vit_tile',
        'source': ('timm', 'vit_large_patch16_224',
                   {'img_size': 224, 'patch_size': 16, 'init_values': 1e-5, 'num_classes': 0, 'dynamic_img_size': True}),
        'model_id': 'UNI v1 (MahmoodLab/UNI, ViT-L/16, MASS-100K)',
        'weights': 'pytorch_model.bin',
        'weights_dir': os.path.join(WEIGHTS_DIR, 'uni'),      # default folder; --ckpt_dir overrides
        'gated': True,
        'transform': ('torchvision', 224, IMAGENET_MEAN, IMAGENET_STD),
        'prefix_tokens': 1, 'register_tokens': 0, 'patch_px': 16, 'input_px': 224, 'tile_sp': 14,
        'offsets': (0, 4, 7, 11),
        'model_um_per_px': 0.5,
        'dims': {'token': 1024, 'cls': 1024, 'rgb': 3},
        'output': 'embeddings-uni.pickle', 'legacy': ['embeddings-uni-tile.pickle'],
    },
    'virchow2': {
        'method': 'vit_tile',
        'source': ('timm_hub', 'hf-hub:paige-ai/Virchow2',
                   {'pretrained': True, 'mlp_layer': 'timm.layers.SwiGLUPacked', 'act_layer': 'torch.nn.SiLU'}),
        'model_id': 'Virchow2 (paige-ai/Virchow2, ViT-H/14, 4 register tokens)',
        'weights': 'model.safetensors',
        'weights_dir': os.path.join(WEIGHTS_DIR, 'virchow2'),   # the hub snapshot's config.json + model.safetensors
        'gated': True,
        'transform': ('timm_resolved',),
        'prefix_tokens': 5, 'register_tokens': 4, 'patch_px': 14, 'input_px': 224, 'tile_sp': 16,
        'offsets': (0, 4, 8, 12),
        'model_um_per_px': 'mixed (trained at several magnifications)',
        'dims': {'token': 1280, 'cls': 1280, 'rgb': 3},
        'output': 'embeddings-virchow2.pickle', 'legacy': ['embeddings-virchow2-tile.pickle'],
    },
}


def check(name):
    e = ENCODERS[name]
    if e['method'] == 'vit_tile':
        assert e['input_px'] % e['patch_px'] == 0 and e['input_px'] // e['patch_px'] == e['tile_sp'], \
            f'{name}: one patch token must be one superpixel (input_px / patch_px == tile_sp)'
        assert e['dims']['rgb'] == 3
    return e


def tile_px(name):
    e = ENCODERS[name]
    return e['tile_px'] if e['method'] == 'hipt' else e['tile_sp'] * SUPERPIXEL_PX


def seen_um_per_px(name):
    """resolution of the slide as the model sees it (slide pixels resized from tile_px to input_px)"""
    e = ENCODERS[name]
    return SLIDE_UM_PER_PX if e['method'] == 'hipt' else SLIDE_UM_PER_PX * tile_px(name) / e['input_px']
