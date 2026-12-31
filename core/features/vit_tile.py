"""Tiled ViT foundation-model features (UNI, Virchow2, or any 'vit_tile' entry of features/registry.py) on the
16-px superpixel grid: per superpixel [its patch token | the tile's CLS token | mean RGB], averaged over the shifted
tilings. Model construction and image transform follow each model card (registry 'source' and 'transform'); fp32 with
TF32 off; no randomness. Computation moved unchanged from extract_features_tile.py (md5 bf751c74, which made
inputs/features/{uni_tile,virchow2_tile} of CRC-P2-downsampled)."""
import importlib
import json
import os
import pickle
import resource
import sys
import time

import numpy as np
from PIL import Image

from features.registry import ENCODERS, SLIDE_UM_PER_PX, check, seen_um_per_px, tile_px
from features.tiling import extract, md5, mean_rgb, tiles

Image.MAX_IMAGE_PIXELS = None
UNI_CKPT_DEFAULT = ENCODERS['uni']['weights_dir'] + '/'     # scripts/weights/uni/


def _resolve(kwargs):
    """'module.attr' strings in the registry kwargs -> objects (e.g. timm.layers.SwiGLUPacked)"""
    out = {}
    for k, v in kwargs.items():
        if isinstance(v, str) and k in ('mlp_layer', 'act_layer'):
            mod, attr = v.rsplit('.', 1)
            v = getattr(importlib.import_module(mod), attr)
        out[k] = v
    return out


def hub_config(e):
    """timm's load_model_config_from_hf, reading the model card's config.json from weights_dir instead of the hub:
    (architecture, pretrained_cfg with 'file' = the local weights, model_args). Same model and weights as
    timm.create_model('hf-hub:<id>', pretrained=True) on the cached snapshot (timm 1.0.11)."""
    from timm.models._hub import load_cfg_from_json
    hf = load_cfg_from_json(os.path.join(e['weights_dir'], 'config.json'))
    if 'pretrained_cfg' not in hf:                           # old form, as in timm
        pcfg = hf
        hf = {'architecture': pcfg.pop('architecture'), 'num_features': pcfg.pop('num_features', None)}
        if 'labels' in pcfg:
            pcfg['label_names'] = pcfg.pop('labels')
        hf['pretrained_cfg'] = pcfg
    pcfg = dict(hf['pretrained_cfg'])
    if 'num_classes' in hf:
        pcfg['num_classes'] = hf['num_classes']
    pcfg['file'] = os.path.join(e['weights_dir'], e['weights'])
    return hf['architecture'], pcfg, hf.get('model_args', {})


def card_transform(name, model=None, pretrained_cfg=None):
    """the model card's image transform (PIL image -> normalised (3, S, S) tensor)"""
    t = ENCODERS[name]['transform']
    if t[0] == 'torchvision':
        from torchvision import transforms
        return transforms.Compose([transforms.Resize(t[1]), transforms.ToTensor(), transforms.Normalize(mean=t[2], std=t[3])])
    from timm.data import resolve_data_config, create_transform
    cfg = resolve_data_config(model.pretrained_cfg, model=model) if model is not None else resolve_data_config(pretrained_cfg=pretrained_cfg)
    return create_transform(**cfg)


def build(name, device='cuda', ckpt_dir=None):
    """model -> (encode, transform, info). encode(x) returns (CLS (B, D), patch tokens (B, g, g, D)) as float64 ndarrays"""
    import torch
    import timm
    e = check(name)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(0)
    kind, arch, kwargs = e['source']
    if kind == 'timm':                                       # local weights (e.g. UNI's gated checkpoint, downloaded)
        model = timm.create_model(arch, **_resolve(kwargs))
        ckpt = os.path.join(ckpt_dir or UNI_CKPT_DEFAULT, e['weights'])
        model.load_state_dict(torch.load(ckpt, map_location='cpu'), strict=True)
    else:                                                    # hub model, its snapshot files in weights_dir (no network)
        hub_arch, pcfg, model_args = hub_config(e)
        model = timm.create_model(hub_arch, pretrained_cfg=pcfg, **{**model_args, **_resolve(kwargs)})
        ckpt = pcfg['file']
    assert model.num_classes == 0, 'no classification head expected'
    if e.get('register_tokens'):
        assert model.global_pool == '' and model.num_reg_tokens == e['register_tokens'], (model.global_pool, model.num_reg_tokens)
    model = model.eval().to(device)
    transform = card_transform(name, model=model)
    npre, g = model.num_prefix_tokens, e['input_px'] // model.patch_embed.patch_size[0]
    assert (npre, g, model.patch_embed.patch_size[0]) == (e['prefix_tokens'], e['tile_sp'], e['patch_px']), (npre, g)

    def encode(x):
        with torch.no_grad():
            f = model.forward_features(torch.from_numpy(x).to(device))        # final LayerNorm applied
        assert f.shape[1] == npre + g * g, (f.shape, npre, g)
        f = f.double().cpu().numpy()
        return f[:, 0], f[:, npre:].reshape(len(x), g, g, -1)                # timm: patches row-major
    info = {'checkpoint': ckpt, 'checkpoint_md5': md5(ckpt), 'num_prefix_tokens': npre, 'grid': g,
            'patch_px': model.patch_embed.patch_size[0], 'embed_dim': model.embed_dim, 'transform': repr(transform),
            'torch': torch.__version__, 'timm': timm.__version__}
    return encode, transform, info


def run(name, prefix, out_file, device='cuda', batch_size=32, ckpt_dir=None, code_files=()):
    """features of <prefix>he.jpg -> out_file (pickle of the float32 (H/16, W/16, C) array) + out_file.json"""
    import torch
    e = check(name)
    assert not os.path.exists(out_file), f'{out_file} exists (not overwritten)'
    t_start = time.time()
    he = prefix + 'he.jpg'
    img = np.array(Image.open(he).convert('RGB'))
    rgb = mean_rgb(img)
    t_load = time.time()
    encode, transform, info = build(name, device, ckpt_dir)
    t_model = time.time()
    if device.startswith('cuda'):
        torch.cuda.reset_peak_memory_stats()
    tok, cls, cnt = extract(img, e, encode, transform, batch_size, log=lambda *s: print(*s, flush=True), name=name)
    t_extract = time.time()
    feats = np.concatenate([tok, cls, rgb.transpose(1, 2, 0)], axis=-1)
    os.makedirs(os.path.dirname(os.path.abspath(out_file)), exist_ok=True)
    with open(out_file, 'wb') as f:
        pickle.dump(feats, f, protocol=4)
    t_end = time.time()
    n_tiles = sum(1 for _ in tiles(cnt.shape[0], cnt.shape[1], e['tile_sp'], e['offsets']))
    d = e['dims']
    meta = {'encoder': name, 'method': 'vit_tile: per superpixel [patch token | tile CLS | mean RGB], averaged over '
                                       f'{len(e["offsets"]) ** 2} shifted tilings; no smoothing',
            'model_id': e['model_id'], 'source': list(e['source'][:2]), 'gated_weights': e['gated'], **info,
            'tile_sp': e['tile_sp'], 'tile_px': tile_px(name), 'input_px': e['input_px'], 'offsets': list(e['offsets']),
            'slide_um_per_px': SLIDE_UM_PER_PX, 'seen_um_per_px': seen_um_per_px(name), 'model_um_per_px': e['model_um_per_px'],
            'shape': list(feats.shape),
            'layout': {'token': [0, d['token']], 'cls': [d['token'], d['token'] + d['cls']],
                       'rgb': [d['token'] + d['cls'], feats.shape[-1]]},
            'forward_passes': n_tiles, 'contributions_per_superpixel': int(cnt[0, 0]), 'batch_size': batch_size,
            'precision': 'fp32, TF32 off (matmul and cuDNN), no autocast',
            'he_jpg': os.path.abspath(he), 'he_jpg_md5': md5(he), 'output': os.path.abspath(out_file), 'output_md5': md5(out_file),
            'code_md5': {os.path.basename(p): md5(p) for p in code_files},
            'seconds': {'load_image': round(t_load - t_start, 1), 'load_model': round(t_model - t_load, 1),
                        'extract': round(t_extract - t_model, 1), 'save': round(t_end - t_extract, 1),
                        'total': round(t_end - t_start, 1)},
            'gpu': torch.cuda.get_device_name(0) if device.startswith('cuda') else None,
            'peak_gpu_memory_allocated_gb': round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.startswith('cuda') else None,
            'peak_gpu_memory_reserved_gb': round(torch.cuda.max_memory_reserved() / 1e9, 2) if device.startswith('cuda') else None,
            'peak_rss_gb': round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2),
            'host': os.uname().nodename, 'lsf_job': os.environ.get('LSB_JOBID'), 'python': sys.version.split()[0]}
    json.dump(meta, open(out_file + '.json', 'w'), indent=1)
    print(json.dumps(meta, indent=1))
    return out_file


def self_test():
    """Stub encoders whose patch token is the mean of the token's input pixels and whose CLS is the tile mean: the
    token part must reproduce each superpixel's own normalised mean RGB (uni: exactly; virchow2: through the
    256 -> 224 resize, so closest to its own superpixel among itself and its 4 neighbours). No weights, CPU."""
    from einops import reduce
    from features.registry import SUPERPIXEL_PX as SP, IMAGENET_MEAN, IMAGENET_STD
    rng = np.random.default_rng(0)
    H, W = 37, 45                                              # superpixels, not multiples of the tile size
    base = rng.integers(0, 256, (H, W, 3)).astype(np.uint8)
    img = np.repeat(np.repeat(base, SP, 0), SP, 1)             # piecewise-constant superpixels
    img = np.clip(img.astype(int) + rng.integers(-20, 21, img.shape), 0, 255).astype(np.uint8)
    target = (reduce(img.astype(np.float64) / 255.0, '(h1 h) (w1 w) c -> h1 w1 c', 'mean', h=SP, w=SP)
              - np.array(IMAGENET_MEAN)) / np.array(IMAGENET_STD)
    tf = {'uni': card_transform('uni'), 'virchow2': card_transform('virchow2', pretrained_cfg=hub_config(check('virchow2'))[1])}
    for enc in ('uni', 'virchow2'):
        e = check(enc)
        S, p = e['input_px'], e['patch_px']; g = S // p

        def encode(x):
            t = x.reshape(len(x), 3, g, p, g, p).mean((3, 5)).transpose(0, 2, 3, 1)
            return x.mean((2, 3)), t
        tok, cls, cnt = extract(img, e, encode, tf[enc], batch_size=16, log=lambda *a: None, name=enc)
        err = np.abs(tok - target).max()
        inner = target[1:-1, 1:-1]
        d_self = np.abs(tok[1:-1, 1:-1] - inner).mean()
        d_nb = {k: np.abs(tok[1:-1, 1:-1] - target[1 + dy:H - 1 + dy, 1 + dx:W - 1 + dx]).mean()
                for k, (dy, dx) in {'up': (-1, 0), 'down': (1, 0), 'left': (0, -1), 'right': (0, 1)}.items()}
        print(f'{enc}: contributions {np.unique(cnt)}, max |token - own mean RGB| {err:.2e}, mean |diff| own '
              f'{d_self:.4f} vs neighbours ' + ', '.join(f'{k} {v:.4f}' for k, v in d_nb.items()))
        assert (cnt == len(e['offsets']) ** 2).all()
        assert d_self < min(d_nb.values())
        if enc == 'uni':
            assert err < 1e-5, err
    print('self-test passed')
