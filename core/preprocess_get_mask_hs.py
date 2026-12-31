import os
import sys
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "HistoSweep"))  # vendored HistoSweep (2025-05-14)
from utils import load_image
from saveParameters import saveParams
from computeMetrics import compute_metrics
from densityFiltering import compute_low_density_mask
from textureAnalysis import run_texture_analysis
from repro_config import cfg, pin_threads
from ratioFiltering import run_ratio_filtering
from generateMask import generate_final_mask
from additionalPlots import generate_additionalPlots
import shutil
import argparse

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('pref', type=str)
    # HistoSweep settings; defaults = the values used for the paper's masks (get_mask_hs.py, 2025-05-14)
    parser.add_argument('--patch_size', type=int, default=16, help='superpixel size in pixels')
    parser.add_argument('--density_thresh', type=float, default=100)
    parser.add_argument('--clean_background', type=int, choices=[0, 1], default=1,
                        help='1: remove fibrous/background regions (set 0 to preserve them)')
    parser.add_argument('--min_size', type=int, default=10, help='minimum connected component size (superpixels)')
    parser.add_argument('--glcm_levels', type=int, default=64)
    parser.add_argument('--gmm_seed', type=int, default=cfg('SEED_HISTOSWEEP_GMM'),
                        help='random_state of the texture GaussianMixture (repro_config.sh SEED_HISTOSWEEP_GMM)')
    parser.add_argument('--gmm_n_init', type=int, default=cfg('N_INIT_HISTOSWEEP_GMM'))
    args = parser.parse_args()
    return args

def main():
    args = get_args()
    pin_threads()   # after all imports: thread pools of this process = repro_config.sh (logged)
    pref = args.pref
    
    img = load_image(pref + 'he.jpg')

    patch_size = args.patch_size
    density_thresh = args.density_thresh
    clean_background_flag = bool(args.clean_background)  # 0 to preserve fibrous regions otherwise filtered out
    min_size = args.min_size  # smaller keeps more fibrous areas (e.g. adipose); larger removes more debris

    he_std_norm_image_, he_std_image_, z_v_norm_image_, z_v_image_, ratio_norm_, ratio_norm_image_ = compute_metrics(img, patch_size=patch_size)

    # identify low density superpixels
    mask1_lowdensity = compute_low_density_mask(z_v_image_, he_std_image_, ratio_norm_, density_thresh=density_thresh)
    print('Total selected for density filtering: ', mask1_lowdensity.sum())
    mask1_lowdensity_update = run_texture_analysis(prefix=pref, image=img, tissue_mask=mask1_lowdensity, patch_size=patch_size, glcm_levels=args.glcm_levels,
                                                   random_state=args.gmm_seed, n_init=args.gmm_n_init)
    # identify low ratio superpixels
    mask2_lowratio, otsu_thresh = run_ratio_filtering(ratio_norm_, mask1_lowdensity_update)
    print('Total selected for ratio filtering: ', mask2_lowratio.sum())

    generate_final_mask(prefix=pref, he=img, 
                        mask1_updated = mask1_lowdensity_update, mask2 = mask2_lowratio, 
                        clean_background = clean_background_flag, 
                        super_pixel_size=patch_size, minSize = min_size)

    shutil.copy2(f"{pref}HistoSweep_Output/mask-small.png", f"{pref}mask-small-hs.png")

    output_folder = f"{pref}HistoSweep_Output"
    # if os.path.exists(output_folder) and os.path.isdir(output_folder):
    #     shutil.rmtree(output_folder)


if __name__ == '__main__':
    main()



























