import argparse
import os
import numpy as np
from sklearn.model_selection import GroupKFold

from utils import load_mask, save_image
from repro_config import pin_threads


def get_block_kfolds_masks(mask, block_size=8, n_folds=10):
    """GroupKFold (scikit-learn; deterministic, no shuffling) over block_size x block_size superpixel blocks
    of the True pixels of `mask`, one group per block (id "row_col"). Groups are dealt largest first to the
    fold with the fewest pixels so far."""
    coords = np.stack(np.where(mask), axis=1)  # y, x

    if coords.shape[0] == 0:
        raise ValueError("mask has no True pixels.")

    block_y = coords[:, 0] // block_size
    block_x = coords[:, 1] // block_size
    groups = np.array([f"{y}_{x}" for y, x in zip(block_y, block_x)])

    n_groups = np.unique(groups).size
    if n_groups < n_folds:
        raise ValueError(
            f"Not enough spatial blocks for {n_folds} folds: only {n_groups} blocks."
        )

    dummy_x = np.zeros((coords.shape[0], 1))
    dummy_y = np.zeros(coords.shape[0])

    gkf = GroupKFold(n_splits=n_folds)

    train_masks = []
    test_masks = []

    for train_idx, test_idx in gkf.split(dummy_x, dummy_y, groups):
        train_mask = np.zeros(mask.shape, dtype=bool)
        test_mask = np.zeros(mask.shape, dtype=bool)

        train_coords = coords[train_idx]
        test_coords = coords[test_idx]

        train_mask[train_coords[:, 0], train_coords[:, 1]] = True
        test_mask[test_coords[:, 0], test_coords[:, 1]] = True

        train_masks.append(train_mask)
        test_masks.append(test_mask)

    return train_masks, test_masks


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mask", required=True, help="Input mask path")
    parser.add_argument("--out_prefix", required=True, help="Output prefix")
    parser.add_argument("--block_size", type=int, default=8)
    parser.add_argument("--n_folds", type=int, default=10)
    return parser.parse_args()


def main():
    args = get_args()
    pin_threads()   # after all imports: thread pools of this process = repro_config.sh (logged)

    mask = load_mask(args.mask) > 0

    print("Input mask:", args.mask)
    print("Mask shape:", mask.shape)
    print("Mask pixels:", int(mask.sum()))

    train_masks, test_masks = get_block_kfolds_masks(
        mask,
        block_size=args.block_size,
        n_folds=args.n_folds,
    )

    out_dir = os.path.dirname(args.out_prefix)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    for i, (train_mask, test_mask) in enumerate(zip(train_masks, test_masks)):
        train_path = f"{args.out_prefix}_train_fold_{i}.png"
        test_path = f"{args.out_prefix}_test_fold_{i}.png"

        save_image(train_mask.astype(np.uint8) * 255, train_path)
        save_image(test_mask.astype(np.uint8) * 255, test_path)

        print(
            f"Fold {i}: "
            f"train={int(train_mask.sum())}, "
            f"test={int(test_mask.sum())}, "
            f"overlap={int((train_mask & test_mask).sum())}"
        )

    print("Done.")


if __name__ == "__main__":
    main()