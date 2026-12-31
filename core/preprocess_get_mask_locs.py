import numpy as np
import pandas as pd
import argparse 
from utils import load_image, save_image, load_locs, load_cnts, remove_duplicate_locs
from repro_config import cfg, pin_threads


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('pref', type=str)
    args = parser.parse_args()
    return args


def main():
    args = get_args()
    pin_threads()   # after all imports: thread pools of this process = repro_config.sh (logged)

    pref = args.pref
    factor = 16

    locs_df = load_locs(pref)   
    cnts_df = load_cnts(pref)
    print((locs_df.index == cnts_df.index).all())
    print(f"The number of locs before removing duplicates is {locs_df.shape}")
    
    locs_df, cnts_df, _ = remove_duplicate_locs(locs_df, cnts_df)
    print(f"The number of locs after removing duplicates is {locs_df.shape}")
    print(locs_df.head())
    
    he_full = load_image(f"{pref}he.jpg")
    he_full_shape = he_full.shape
    print(f"The shape of the full HE image is {he_full_shape}") 
    he_small_shape = (he_full_shape[0] // factor, he_full_shape[1] // factor)
    print(f"The shape of the small HE image is {he_small_shape}")

    locs_mask = np.zeros(he_small_shape, dtype=bool)
    locs_mask[locs_df['y'], locs_df['x']] = True

    save_image(locs_mask.astype(np.uint8) * 255, f"{pref}mask-small-locs.png")


if __name__ == '__main__':
    main()
