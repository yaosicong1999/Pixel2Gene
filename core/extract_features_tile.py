"""Deprecated: use extract_features.py --encoder {uni,virchow2}. Kept with its command line so that existing job
scripts keep working; the computation (moved unchanged) is features/vit_tile.py + features/tiling.py.
The version of this file that made CRC-P2-downsampled inputs/features/{uni_tile,virchow2_tile} (md5 bf751c74) is in
the repository history (tag r2-crcp2d-benchmark).
usage: python extract_features_tile.py --prefix DIR/ --encoder {uni,virchow2} --out FILE [--ckpt_dir DIR] [--batch_size 32]
       python extract_features_tile.py --self_test"""
import argparse
import os
import sys

REPO = os.path.dirname(os.path.abspath(__file__))
if REPO not in sys.path:
    sys.path.insert(0, REPO)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--prefix')
    ap.add_argument('--encoder', choices=['uni', 'virchow2'])
    ap.add_argument('--out', help='output pickle')
    ap.add_argument('--ckpt_dir', default=None)
    ap.add_argument('--batch_size', type=int, default=32)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--self_test', action='store_true')
    a = ap.parse_args()
    from features import vit_tile
    if a.self_test:
        return vit_tile.self_test()
    code = [os.path.abspath(__file__)] + [os.path.join(REPO, 'features', f) for f in ('registry.py', 'tiling.py', 'vit_tile.py')]
    vit_tile.run(a.encoder, a.prefix, a.out, a.device, a.batch_size, a.ckpt_dir, code_files=code)


if __name__ == '__main__':
    main()
