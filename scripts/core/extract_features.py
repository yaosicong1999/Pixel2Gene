"""Histology features on the 16-px (8 µm at 0.5 µm/px) superpixel grid: one entry point for every encoder.

  python extract_features.py --encoder {hipt,uni,virchow2} --prefix DIR/ [--out DIR/] [--device cuda] [--batch_size 32]
         [--ckpt_dir DIR (uni: the folder of pytorch_model.bin)] [--smoothen-method none|cv (hipt)] [--seed N (hipt)]
      reads DIR/he.jpg; writes OUT/embeddings-<encoder>.pickle and OUT/embeddings-<encoder>.pickle.json (method, layout of
      the dims, model ID and weights md5, precision, forward passes, timings, GPU, peak memory, md5s). OUT defaults to
      DIR. Existing files are never overwritten.
  python extract_features.py PREFIX [--device ...] [--smoothen-method cv] [--seed N] ...
      the HIPT command line of the preprocessing pipeline, unchanged: features/hipt_extract.py writes
      PREFIX/embeddings-hipt-raw.pickle and PREFIX/embeddings-hipt-smooth.pickle (legacy names, read by the loader as
      emb_type hipt_raw / hipt_smooth).
  python extract_features.py --self_test
      the tiling / token-to-superpixel mapping of the tiled encoders with stub models (no weights, CPU).

Encoders, their weights, preprocessing, token layout and output dims: features/registry.py. HIPT's computation is
features/hipt_extract.py (the former extract_features.py), unchanged. UNI and Virchow2: features/vit_tile.py and
features/tiling.py (moved unchanged from extract_features_tile.py). The revision-1 extractors (one centred crop per
superpixel) are in legacy/ and are not part of this command line.
Environment: conda env pixel2gene for all three (Pillow 10.2.0 PyPI wheel with libjpeg-turbo: the decoded
H&E pixels, hence the features, depend on the JPEG decoder; timm 1.0.11 for UNI / Virchow2). The thread pools follow
repro_config.sh (source it as the pipeline does)."""
import argparse
import os
import sys

REPO = os.path.dirname(os.path.abspath(__file__))
if REPO not in sys.path:
    sys.path.insert(0, REPO)


def main():
    if len(sys.argv) > 1 and '--encoder' not in sys.argv and '--self_test' not in sys.argv:
        from features import hipt_extract          # legacy HIPT command line (preprocess_pipeline.sh), unchanged
        return hipt_extract.main()
    from features.registry import ENCODERS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--encoder', choices=list(ENCODERS))
    ap.add_argument('--prefix', help='folder with he.jpg')
    ap.add_argument('--out', default=None, help='output folder (default: --prefix)')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--batch_size', type=int, default=32, help='tiles per forward pass (uni, virchow2)')
    ap.add_argument('--ckpt_dir', default=None, help='uni: folder of the downloaded checkpoint (pytorch_model.bin); default scripts/weights/uni/')
    ap.add_argument('--smoothen-method', dest='smoothen', default='none', help='hipt only: none (raw) or cv')
    ap.add_argument('--seed', type=int, default=None, help='hipt only (default repro_config.sh SEED_FEATURES)')
    ap.add_argument('--self_test', action='store_true')
    a = ap.parse_args()
    if a.self_test:
        from features import vit_tile
        return vit_tile.self_test()
    assert a.encoder and a.prefix, '--encoder and --prefix are required'
    prefix = os.path.abspath(a.prefix) + '/'
    out = os.path.abspath(a.out or a.prefix) + '/'
    code = [os.path.abspath(__file__)] + [os.path.join(REPO, 'features', f) for f in
                                          ('registry.py', 'tiling.py', 'vit_tile.py', 'hipt.py', 'hipt_extract.py')]
    if ENCODERS[a.encoder]['method'] == 'hipt':
        from features import hipt
        return hipt.run(prefix, out, a.device, a.seed, None if a.smoothen.lower() in ('none', '') else a.smoothen,
                        code_files=code + [os.path.join(REPO, f) for f in ('hipt_4k.py', 'hipt_model_utils.py')])
    from features import vit_tile
    return vit_tile.run(a.encoder, prefix, out + ENCODERS[a.encoder]['output'], a.device, a.batch_size, a.ckpt_dir,
                        code_files=code)


if __name__ == '__main__':
    main()
