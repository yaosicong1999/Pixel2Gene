import sys
import os

import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPRegressor
import matplotlib.pyplot as plt

from utils import (
        load_tsv, load_parquet, load_pickle, save_pickle, load_image, save_image,
        read_lines)
from image import smoothen


class NearestNeighborsRegressor():

    def __init__(self, n_neighbors, weights):
        self.nbrs = NearestNeighbors(n_neighbors=n_neighbors)
        self.weights = weights

    def fit(self, x):
        self.nbrs.fit(x)

    def predict_x(self, x):
        # get neighbor indices and weights
        distances, indices = self.nbrs.kneighbors(x)
        if self.weights == 'uniform':
            wts = np.ones_like(distances)
        elif self.weights == 'distance':
            wts = 1.0 / (distances + 1e-12)
        else:
            raise ValueError('Weight function not recognized')
        wts /= wts.sum(1, keepdims=True)
        self.wts = wts
        self.indices = indices

    def predict_y(self, y):
        assert y.ndim == 2
        y_neighbors = y[self.indices]
        y_mean = (y_neighbors * self.wts[..., np.newaxis]).sum(1)
        y_diffsq = (y_neighbors - y_mean[..., np.newaxis, :])**2
        y_variance = (y_diffsq * self.wts[..., np.newaxis]).sum(1)
        return y_mean, y_variance


# def draw_overlay(locs, embs, radius, outfile):
#     em = embs[..., :3]
#     em -= np.nanmin(em)
#     em /= np.nanmax(em)
#     save_image(
#             draw_spots(
#                 locs,
#                 (em*255).astype(np.uint8),
#                 rad=radius, color=128),
#             outfile)


def log_normal(mean, variance):
    mean_new = np.exp(mean + variance * 0.5)
    variance_new = (
            (np.exp(variance) - 1)
            * np.exp(mean * 2 + variance))
    return mean_new, variance_new


def impute_by_neighbors(
        y_train, x_train, x_test, prefix,
        n_neighbors=5, weights='uniform'):
    y_train = y_train.astype(np.float32)

    model = NearestNeighborsRegressor(
            n_neighbors=n_neighbors, weights=weights)
    model.fit(x=x_train)
    mask = np.isfinite(x_test).all(-1)
    model.predict_x(x_test[mask])

    for name, y_tra in y_train.items():
        y_tra = y_tra.to_numpy()
        y_mea, y_var = model.predict_y(y_tra[..., np.newaxis])
        y_mea_arr = np.full(
                x_test.shape[:-1], np.nan, dtype=y_tra.dtype)
        y_var_arr = np.full(
                x_test.shape[:-1], np.nan, dtype=y_tra.dtype)
        y_mea_arr[mask] = y_mea[..., 0]
        y_var_arr[mask] = y_var[..., 0]
        save_pickle(y_mea_arr, f'{prefix}mean/{name}.pickle')
        save_pickle(y_var_arr, f'{prefix}variance/{name}.pickle')


def impute_by_neural(y_train, x_train, x_test, prefix, **kwargs):
    model = MLPRegressor(
            hidden_layer_sizes=(128, 128, 128, 128), activation='relu',
            learning_rate='adaptive', learning_rate_init=1e-3,
            batch_size=100, max_iter=10000, tol=1e-6,
            alpha=1e-2,
            random_state=0, verbose=True)

    x_train = x_train.copy()
    x_test = x_test.copy()
    y_train = y_train.copy()

    names = y_train.columns
    y_train = y_train.to_numpy()
    y_train = y_train.astype(np.float32)

    x_mean = x_train.mean(0)
    x_std = x_train.std(0)
    x_train -= x_mean
    x_train /= x_std + 1e-12

    y_min = y_train.min(0)
    y_max = y_train.max(0)
    y_train -= y_min
    y_train /= (y_max - y_min) + 1e-12

    model.fit(x_train, y_train)

    x_test = x_test - x_mean
    x_test = x_test / (x_std + 1e-12)
    mask = np.isfinite(x_test).all(-1)
    y_test = model.predict(x_test[mask])
    y_test = np.clip(y_test, 0, 1)
    # threshold = 0.1
    # y_test[y_test < threshold] = 0.0

    y_test *= y_max - y_min
    y_test += y_min

    y_test_arr = np.full(
            (x_test.shape[:-1] + y_test.shape[-1:]),
            np.nan, dtype=y_test.dtype)
    y_test_arr[mask] = y_test

    idx = np.where(names == 'MS4A1')[0][0]
    aa = y_test_arr[..., idx].copy()
    aa -= np.nanmin(aa)
    aa /= np.nanmax(aa)
    cmap = plt.get_cmap('turbo')
    img = cmap(aa)[..., :3]
    save_image((img * 255).astype(np.uint8), 'a.png')

    return y_test_arr, names


def impute(y_train, x_train, x_test, prefix, method, **kwargs):

    if method == 'neighbors':
        impute_by_neighbors(y_train, x_train, x_test, prefix, **kwargs)
    elif method == 'neural':
        impute_by_neural(y_train, x_train, x_test, prefix, **kwargs)
    else:
        raise ValueError('Method not recognized.')


# Feature types (emb_type) -> files in the data prefix; the first file that exists is read.
#   hipt, uni, virchow2: extract_features.py --encoder <name> (unified names); features/registry.py has the layouts
#   aliases of the same features under earlier names (frozen and running trials): hipt_raw (the preprocessing
#   pipeline's embeddings-hipt-raw.pickle), uni_tile, virchow2_tile (extract_features_tile.py, 2026-11-20)
#   hipt_smooth: HIPT smoothed by the pipeline (this was emb_type 'hipt' before 2026-11-21)
#   uni_legacy, virchow2_legacy: legacy/uni.py and legacy/virchow2.py (revision 1 only; these were 'uni' and 'virchow2')
EMB_FILES = {
    'hipt': ['embeddings-hipt.pickle'],
    'uni': ['embeddings-uni.pickle'],
    'virchow2': ['embeddings-virchow2.pickle'],
    'hipt_raw': ['embeddings-hipt.pickle', 'embeddings-hipt-raw.pickle'],
    'uni_tile': ['embeddings-uni.pickle', 'embeddings-uni-tile.pickle'],
    'virchow2_tile': ['embeddings-virchow2.pickle', 'embeddings-virchow2-tile.pickle'],
    'hipt_smooth': ['embeddings-hipt-smooth.pickle'],
    'uni_legacy': ['embeddings-uni-raw.pickle'],
    'virchow2_legacy': ['embeddings-virchow2-smooth.pickle'],
    'uni_pca': ['embedding_uni-pca.npy'],
    'uni_pca_gene_pca': ['embedding_uni-pca-gene-pca.npy'],
}
# files that 'hipt', 'uni' and 'virchow2' meant before the unified names: never read silently under the new meaning
EMB_OLD_MEANING = {'hipt': ('embeddings-hipt-smooth.pickle', 'hipt_smooth (smoothed, the old meaning) or hipt_raw (raw)'),
                   'uni': ('embeddings-uni-raw.pickle', 'uni_legacy (legacy/uni.py, revision 1) or uni_tile'),
                   'virchow2': ('embeddings-virchow2-smooth.pickle', 'virchow2_legacy (legacy/virchow2.py, revision 1) or virchow2_tile')}


def get_embeddings(prefix, emb_type='hipt'):
    if emb_type not in EMB_FILES:
        raise ValueError(f'unknown emb_type {emb_type!r}; known: {sorted(EMB_FILES)}')
    found = [f for f in EMB_FILES[emb_type] if os.path.exists(f'{prefix}{f}')]
    if not found:
        old = EMB_OLD_MEANING.get(emb_type)
        if old and os.path.exists(f'{prefix}{old[0]}'):
            raise FileNotFoundError(f'{prefix}: no {EMB_FILES[emb_type][0]}, but {old[0]} exists. emb_type {emb_type!r} now '
                                    f'means the unified extract_features.py output; for the old file use {old[1]}')
        raise FileNotFoundError(f'{prefix}: none of {EMB_FILES[emb_type]} (emb_type {emb_type!r})')
    path = f'{prefix}{found[0]}'
    embs = np.load(path) if path.endswith('.npy') else load_pickle(path)
    if isinstance(embs, dict):
        keys = ['cls', 'sub', 'rgb']
        embs_list = [embs[k] for k in keys if k in embs and embs[k] is not None]
        embs = np.concatenate(embs_list, axis=0)
        embs = embs.transpose(1, 2, 0)
    print(embs.shape)
    return embs


def smoothen_batch(embs, **kwargs):
    embs_batches = np.array_split(embs, 8, axis=-1)
    embs_smooth = np.concatenate(
            [smoothen(e, **kwargs) for e in embs_batches], -1)
    return embs_smooth
