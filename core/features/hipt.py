"""HIPT features through the unified entry point. The computation is features/hipt_extract.py, the former
extract_features.py, unchanged (its output is byte-identical to the paper embeddings and must stay so): it is run
through its own command line. This adapter only (1) lets it read <prefix>he.jpg while writing into another folder (a
link to he.jpg in the output folder, removed afterwards), (2) renames its raw output embeddings-hipt-raw.pickle to the
unified name, and (3) writes the sidecar .json."""
import json
import os
import resource
import sys
import time

from features.registry import ENCODERS
from features.tiling import md5

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(prefix, out_dir, device='cuda', seed=None, smoothen=None, code_files=()):
    import torch
    from features import hipt_extract
    e = ENCODERS['hipt']
    prefix, out_dir = os.path.abspath(prefix) + '/', os.path.abspath(out_dir) + '/'
    os.makedirs(out_dir, exist_ok=True)
    out_file = out_dir + e['output']
    for f in [out_file] + [out_dir + n for n in e['legacy']] + [out_dir + 'embeddings-hipt-smooth.pickle']:
        assert not os.path.exists(f), f'{f} exists (not overwritten)'
    link = None
    if out_dir != prefix:
        assert not os.path.lexists(out_dir + 'he.jpg'), out_dir + 'he.jpg'
        link = out_dir + 'he.jpg'
        os.symlink(prefix + 'he.jpg', link)
    argv = [os.path.join(REPO, 'extract_features.py'), out_dir, '--device', device,
            '--smoothen-method', smoothen if smoothen else 'none'] + (['--seed', str(seed)] if seed is not None else [])
    cwd, sys_argv = os.getcwd(), sys.argv
    t0 = time.time()
    try:
        os.chdir(REPO)                          # run from core/, as the legacy command line did (weights: registry)
        sys.argv = argv
        if device.startswith('cuda'):
            torch.cuda.reset_peak_memory_stats()
        hipt_extract.main()
    finally:
        sys.argv = sys_argv
        os.chdir(cwd)
        if link:
            os.remove(link)
    t1 = time.time()
    os.rename(out_dir + e['legacy'][0], out_file)
    weights = e['weights']
    d = e['dims']
    meta = {'encoder': 'hipt', 'method': 'HIPT (features/hipt_extract.py, the former extract_features.py, unchanged): '
                                        'ViT-256 patch tokens (sub) + ViT-4K patch tokens (cls) + mean RGB, averaged over 16 shifts',
            'model_id': e['source'], 'weights': {os.path.basename(w): md5(w) for w in weights},
            'command': ' '.join(argv), 'preprocessing': e['transform'], 'shifts': e['shifts'],
            'tile_px': e['tile_px'], 'input_px': e['input_px'], 'patch_px': e['patch_px'],
            'layout': {'cls': [0, d['cls']], 'sub': [d['cls'], d['cls'] + d['sub']], 'rgb': [d['cls'] + d['sub'], d['cls'] + d['sub'] + d['rgb']]},
            'storage': "pickle of a dict {'cls': 192 x (H/16, W/16), 'sub': 384 x (H/16, W/16), 'rgb': (3, H/16, W/16)} float32; "
                       "impute_by_basic.get_embeddings concatenates cls, sub, rgb",
            'smoothing': smoothen or 'none (raw)', 'precision': e['precision'],
            'he_jpg': prefix + 'he.jpg', 'he_jpg_md5': md5(prefix + 'he.jpg'), 'output': out_file, 'output_md5': md5(out_file),
            'code_md5': {os.path.basename(p): md5(p) for p in code_files},
            'seconds': {'total': round(t1 - t0, 1)},
            'gpu': torch.cuda.get_device_name(0) if device.startswith('cuda') else None,
            'peak_gpu_memory_allocated_gb': round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.startswith('cuda') else None,
            'peak_gpu_memory_reserved_gb': round(torch.cuda.max_memory_reserved() / 1e9, 2) if device.startswith('cuda') else None,
            'peak_rss_gb': round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2),
            'host': os.uname().nodename, 'lsf_job': os.environ.get('LSB_JOBID'), 'python': sys.version.split()[0]}
    json.dump(meta, open(out_file + '.json', 'w'), indent=1)
    print(json.dumps(meta, indent=1))
    return out_file
