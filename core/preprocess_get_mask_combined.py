import argparse
import numpy as np
from utils import load_mask, save_image
from repro_config import cfg, pin_threads

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('mask', nargs='+', help='Input mask paths')
    parser.add_argument('--out', default='mask_intersection.png', help='Output path')
    return parser.parse_args()

def main():
    args = get_args()
    pin_threads()   # after all imports: thread pools of this process = repro_config.sh (logged)
    
    mask_list = []
    for mask in args.mask:
        mask_data = load_mask(mask)
        print(f'{mask}: {mask_data.shape}')
        
        mask_data = mask_data > 0
        mask_list.append(mask_data)

    mask_intersection = mask_list[0]
    for m in mask_list[1:]:
        mask_intersection &= m  

    print(f'Final mask shape: {mask_intersection.shape}')
    print(f'Num True pixels: {mask_intersection.sum()}')

    save_image(mask_intersection.astype(np.uint8) * 255, args.out)
    print(f'Saved to {args.out}')

if __name__ == "__main__":
    main()