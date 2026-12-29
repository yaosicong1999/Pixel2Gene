"""Report which JPEG decoder Pillow uses, and optionally the decoded-array md5 of an image.

IJG libjpeg 9 (conda-forge pillow) and libjpeg-turbo (PyPI pillow wheels) decode the same
he.jpg to different pixels, which changes the HIPT embeddings. The paper-era embeddings were
extracted with libjpeg-turbo, so this warns loudly when it is missing.

Usage:
    python check_pillow_decoder.py [image.jpg] [--strict]
"""

import argparse
import hashlib
import sys

import numpy as np
import PIL
from PIL import Image, features


def main():
    parser = argparse.ArgumentParser(description='Check Pillow\'s JPEG decoder')
    parser.add_argument('image', nargs='?', default=None,
                        help='Optional JPEG to decode; prints the md5 of the decoded array')
    parser.add_argument('--strict', action='store_true',
                        help='Exit with status 1 if libjpeg-turbo is not used')
    args = parser.parse_args()

    turbo = features.check_feature('libjpeg_turbo')
    print(f'Pillow {PIL.__version__} | libjpeg_turbo: {turbo} '
          f'(version {features.version("libjpeg_turbo")}) | jpg codec {features.version_codec("jpg")}')
    if not turbo:
        bar = '!' * 78
        print(f'{bar}\nWARNING: Pillow is NOT using libjpeg-turbo. JPEG decoding (and every embedding\n'
              f'extracted from he.jpg) will differ from the paper-era results. Install the PyPI wheel:\n'
              f'    pip install --no-deps --force-reinstall pillow==10.2.0\n{bar}', file=sys.stderr)

    if args.image is not None:
        Image.MAX_IMAGE_PIXELS = None
        img = np.ascontiguousarray(np.asarray(Image.open(args.image)))
        print(f'{args.image}: shape {img.shape}, decoded-array md5 {hashlib.md5(img.tobytes()).hexdigest()}')

    if args.strict and not turbo:
        sys.exit(1)


if __name__ == '__main__':
    main()
