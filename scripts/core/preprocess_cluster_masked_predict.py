import argparse
import os
from time import time

import numpy as np
from sklearn.cluster import MiniBatchKMeans, KMeans
from sklearn.mixture import GaussianMixture

from utils import load_pickle, save_pickle, load_mask
from visual import plot_labels, plot_label_masks
from repro_config import cfg, pin_threads


def get_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--embs",
        required=True,
        help="Path to image feature pickle. Expected shape: (C, H, W)."
    )
    parser.add_argument(
        "--mask",
        required=True,
        help="Mask used only for fitting clustering model."
    )
    parser.add_argument(
        "--outdir",
        required=True,
        help="Output directory."
    )
    parser.add_argument(
        "--n-clusters",
        type=int,
        required=True,
        help="Number of clusters."
    )
    parser.add_argument(
        "--method",
        default="mbkm",
        choices=["mbkm", "km", "gm"],
        help="Clustering method. Only methods with predict() are supported."
    )
    parser.add_argument(
        "--location-weight",
        type=float,
        default=None,
        help="Optional spatial coordinate weight."
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=100000,
        help="Batch size for predicting all pixels."
    )

    parser.add_argument("--random-state", type=int, default=cfg("SEED_QC_MBKM"),
                        help="clustering random_state (repro_config.sh SEED_QC_MBKM)")
    parser.add_argument("--n-init", type=int, default=None,
                        help="clustering n_init (default: mbkm 3, km 10, gm 1; the pipeline passes N_INIT_QC_MBKM)")
    parser.add_argument("--mbkm-batch-size", type=int, default=cfg("QC_MBKM_BATCH_SIZE"),
                        help="MiniBatchKMeans batch_size (repro_config.sh QC_MBKM_BATCH_SIZE)")
    return parser.parse_args()


def prepare_features(embs, mask=None, location_weight=None):
    """
    embs: np.ndarray, shape (C, H, W)
    mask: optional bool array, shape (H, W)

    Returns:
        x: feature matrix, shape (N, D)
        use_mask: bool mask used to extract x
    """
    finite_mask = np.all(np.isfinite(embs), axis=0)

    if mask is not None:
        use_mask = finite_mask & mask
    else:
        use_mask = finite_mask

    x_feat = np.stack([c[use_mask] for c in embs], axis=-1)

    if location_weight is None:
        return x_feat, use_mask

    x_feat = x_feat.astype(np.float32)
    x_feat -= x_feat.mean(axis=0)
    x_feat /= np.sqrt(x_feat.var(axis=0).sum()) + 1e-8

    locs = np.meshgrid(
        *[np.arange(use_mask.shape[i]) for i in range(use_mask.ndim)],
        indexing="ij"
    )
    locs = np.stack(locs, axis=-1).astype(np.float32)
    locs = locs[use_mask]

    locs -= locs.mean(axis=0)
    locs /= np.sqrt(locs.var(axis=0).sum()) + 1e-8

    x = np.concatenate(
        [
            x_feat * (1.0 - location_weight),
            locs * location_weight,
        ],
        axis=-1
    )

    return x, use_mask


def make_model(method, n_clusters, random_state=0, n_init=None, mbkm_batch_size=1024):
    """n_init default per method: mbkm 3, km 10, gm 1 (scikit-learn <= 1.3 defaults, made explicit)."""
    if n_init is None:
        n_init = {"mbkm": 3, "km": 10, "gm": 1}[method]
    print(f"{method}: n_clusters={n_clusters} random_state={random_state} n_init={n_init}"
          + (f" batch_size={mbkm_batch_size}" if method == "mbkm" else ""))
    if method == "mbkm":
        return MiniBatchKMeans(
            n_clusters=n_clusters,
            init="k-means++",
            batch_size=mbkm_batch_size,
            n_init=n_init,
            random_state=random_state,
            verbose=0,
        )
    if method == "km":
        return KMeans(
            n_clusters=n_clusters,
            init="k-means++",
            n_init=n_init,
            random_state=random_state,
            verbose=0,
        )
    if method == "gm":
        return GaussianMixture(
            n_components=n_clusters,
            covariance_type="diag",
            init_params="k-means++",
            n_init=n_init,
            random_state=random_state,
            verbose=1,
        )
    raise ValueError(f"Unsupported method: {method}")


def predict_in_batches(model, x, batch_size=100000):
    labels = []

    for start in range(0, x.shape[0], batch_size):
        end = min(start + batch_size, x.shape[0])
        labels.append(model.predict(x[start:end]))

    return np.concatenate(labels, axis=0)


def cluster_fit_mask_predict_all(
    embs,
    fit_mask,
    n_clusters,
    method="mbkm",
    location_weight=None,
    batch_size=100000,
    random_state=0,
    n_init=None,
    mbkm_batch_size=1024,
):
    """
    Fit clustering model inside fit_mask, then predict all finite pixels.
    """
    assert embs.ndim == 3, f"Expected embs shape (C, H, W), got {embs.shape}"
    assert fit_mask.shape == embs.shape[1:], (
        f"Mask shape {fit_mask.shape} does not match embedding spatial shape "
        f"{embs.shape[1:]}"
    )

    fit_mask = fit_mask > 0

    print("Preparing fit features...")
    x_fit, used_fit_mask = prepare_features(
        embs,
        mask=fit_mask,
        location_weight=location_weight,
    )

    print(f"Fit pixels: {x_fit.shape[0]}")
    print(f"Feature dimension: {x_fit.shape[1]}")

    if x_fit.shape[0] == 0:
        raise ValueError("No valid pixels found inside fit mask.")

    model = make_model(method, n_clusters, random_state=random_state, n_init=n_init, mbkm_batch_size=mbkm_batch_size)

    print(f"Fitting {method} on masked region...")
    t0 = time()
    labels_fit = model.fit_predict(x_fit)
    print(f"Fit time: {int(time() - t0)} sec")
    print(f"Clusters in fit region: {np.unique(labels_fit).size}")

    print("Preparing all finite features...")
    x_all, finite_mask = prepare_features(
        embs,
        mask=None,
        location_weight=location_weight,
    )

    print(f"Predicting all finite pixels: {x_all.shape[0]}")
    t0 = time()
    labels_all = predict_in_batches(
        model,
        x_all,
        batch_size=batch_size,
    )
    print(f"Predict time: {int(time() - t0)} sec")

    labels_arr = np.full(finite_mask.shape, -1, dtype=np.int32)
    labels_arr[finite_mask] = labels_all.astype(np.int32)

    return labels_arr, model, used_fit_mask, finite_mask


def load_embeddings_as_chw(path):
    """
    Load embeddings and return shape (C, H, W).

    Supported:
    1. dict with keys cls/sub/rgb, each already (C, H, W)
    2. ndarray with shape (H, W, C)
    3. ndarray with shape (C, H, W)
    """
    embs = load_pickle(path)

    if isinstance(embs, dict):
        keys = ["cls", "sub", "rgb"]
        embs_list = [embs[k] for k in keys if k in embs and embs[k] is not None]

        if len(embs_list) == 0:
            raise ValueError(f"No valid embedding keys found in {path}")

        # Original format: each item is (C, H, W), concat to (C_total, H, W)
        embs = np.concatenate(embs_list, axis=0)

    else:
        embs = np.asarray(embs)

        if embs.ndim != 3:
            raise ValueError(f"Expected embedding ndim=3, got shape {embs.shape}")

        # New binned format: (H, W, C)
        # Usually C is much larger than H/W? Actually C can be 384/768/2560,
        # while H/W are spatial dimensions.
        # If last dim looks like channels, transpose to (C, H, W).
        if embs.shape[-1] > 16 and embs.shape[0] != embs.shape[-1]:
            print("Detected embedding format: (H, W, C). Transposing to (C, H, W).")
            embs = embs.transpose(2, 0, 1)
        else:
            print("Assuming embedding format: (C, H, W).")

    if embs.ndim != 3:
        raise ValueError(f"Expected final embedding shape (C, H, W), got {embs.shape}")

    return embs


def main():
    args = get_args()
    pin_threads()   # after all imports: thread pools of this process = repro_config.sh (logged)

    os.makedirs(args.outdir, exist_ok=True)

    print("Loading embeddings...")
    embs = load_embeddings_as_chw(args.embs)
    print(f"Embedding shape after conversion to (C, H, W): {embs.shape}")

    print("Loading fit mask...")
    fit_mask = load_mask(args.mask)
    fit_mask = fit_mask > 0

    print(f"Mask shape: {fit_mask.shape}")
    print(f"Mask pixels: {fit_mask.sum()}")

    labels, model, used_fit_mask, finite_mask = cluster_fit_mask_predict_all(
        embs=embs,
        fit_mask=fit_mask,
        n_clusters=args.n_clusters,
        method=args.method,
        location_weight=args.location_weight,
        batch_size=args.batch_size,
        random_state=args.random_state,
        n_init=args.n_init,
        mbkm_batch_size=args.mbkm_batch_size,
    )

    labels_path = os.path.join(args.outdir, "labels_all.pickle")
    model_path = os.path.join(args.outdir, "cluster_model.pickle")
    fit_mask_path = os.path.join(args.outdir, "fit_mask_used.pickle")
    finite_mask_path = os.path.join(args.outdir, "finite_mask.pickle")

    save_pickle(labels, labels_path)
    save_pickle(model, model_path)
    save_pickle(used_fit_mask, fit_mask_path)
    save_pickle(finite_mask, finite_mask_path)

    print(f"Saved labels: {labels_path}")
    print(f"Saved model: {model_path}")

    plot_labels(
        labels,
        os.path.join(args.outdir, "labels_all.png"),
        white_background=True,
    )

    plot_label_masks(
        labels,
        os.path.join(args.outdir, "masks_all/")
    )

    print("Done.")


if __name__ == "__main__":
    main()


