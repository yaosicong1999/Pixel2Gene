import argparse
import os
import os.path
import pickle

import numpy as np
import torch
torch.set_float32_matmul_precision('medium')

from torch import nn
import pytorch_lightning as pl
from tqdm import tqdm

from impute_by_basic import get_embeddings
from utils import save_pickle, write_lines
import zarr


class FeedForward(nn.Module):

    def __init__(self, n_inp, n_out, activation=None, residual=False):
        super().__init__()
        self.linear = nn.Linear(n_inp, n_out)

        if activation is None:
            activation = nn.LeakyReLU(0.1, inplace=True)

        self.activation = activation
        self.residual = residual

    def forward(self, x, indices=None):
        if indices is None:
            y = self.linear(x)
        else:
            weight = self.linear.weight[indices]
            bias = self.linear.bias[indices]
            y = nn.functional.linear(x, weight, bias)

        y = self.activation(y)

        if self.residual:
            y = y + x

        return y


class ForwardSumNBModel(pl.LightningModule):

    def __init__(self, lr, n_inp, n_out, n_ref=0, true_covet=None, nn_idx_mat=None):
        super().__init__()

        self.lr = lr
        self.n_ref = n_ref
        self.n_out = n_out
        self.true_covet = true_covet
        self.pred_covet = None
        self.nn_idx_mat = nn_idx_mat

        self.net_lat = nn.Sequential(
            FeedForward(n_inp, 256),
            FeedForward(256, 256),
            FeedForward(256, 256),
            FeedForward(256, 256),
        )

        # NB mean must be positive
        self.net_out = FeedForward(
            256,
            n_out,
            activation=nn.Softplus()
        )

        # Needed for checkpoint loading
        self.log_theta = nn.Parameter(torch.zeros(n_out))

        self.save_hyperparameters()

    def inp_to_lat(self, x):
        return self.net_lat.forward(x)

    def lat_to_out(self, x, indices=None):
        return self.net_out.forward(x, indices)

    def forward(self, x, indices=None):
        x = self.inp_to_lat(x)
        x = self.lat_to_out(x, indices)
        return x


def get_predict_data(pref_predict, emb_type="uni"):
    embs_predict = get_embeddings(f'{pref_predict}', emb_type=emb_type)
    embs_predict = embs_predict.astype(np.float32)
    return embs_predict


def normalize_embs_with_train_stats(embs, embs_mean, embs_std):
    embs = embs.copy()
    embs -= embs_mean
    embs /= embs_std + 1e-12
    return embs


def predict_single_lat(model, x):
    x = torch.tensor(x, dtype=torch.float32, device=model.device)
    z = model.inp_to_lat(x)
    z = z.cpu().detach().numpy()
    return z


def predict_single_out(model, z, indices):
    z = torch.tensor(z, dtype=torch.float32, device=model.device)

    # NB model output is predicted positive mean
    y = model.lat_to_out(z, indices=indices)

    y = y.cpu().detach().numpy()
    return y


def predict(
        model_states,
        x_batches,
        name_list,
        output,
        device='cuda'):

    batch_size_outcome = 100

    model_states = [mod.to(device) for mod in model_states]

    print("Computing latent embeddings...")

    z_states_batches = [
        [predict_single_lat(mod, x_bat) for mod in model_states]
        for x_bat in x_batches
    ]

    z_point = np.concatenate([
        np.median(z_states, axis=0)
        for z_states in z_states_batches
    ])

    z_dict = dict(cls=z_point.transpose(2, 0, 1))

    # Optional: uncomment if you want to save gene-level embeddings
    # save_pickle(z_dict, output + 'embeddings-gene.pickle')

    del z_point

    os.makedirs(output + 'cnts-super/', exist_ok=True)

    H = sum(z_states[0].shape[0] for z_states in z_states_batches)
    W = z_states_batches[0][0].shape[1]

    if H * W >= 1500 * 1500:
        max_genes = min(len(name_list), 3000)
        idx_list = np.arange(max_genes)
        name_list = name_list[:max_genes]
        write_lines(name_list, f'{output}predict-gene-names.txt')
    else:
        idx_list = np.arange(len(name_list))
        write_lines(name_list, f'{output}predict-gene-names.txt')

    n_groups_outcome = len(idx_list) // batch_size_outcome + 1
    idx_groups = np.array_split(idx_list, n_groups_outcome)

    print(f"Prediction image shape: H={H}, W={W}")
    print(f"Number of genes to predict: {len(idx_list)}")
    print(f"Number of outcome groups: {len(idx_groups)}")

    for idx_grp in tqdm(idx_groups, desc="Predicting & Saving"):
        if len(idx_grp) == 0:
            continue

        name_grp = name_list[idx_grp]

        y_grp = np.concatenate([
            np.median([
                predict_single_out(mod, z, idx_grp)
                for mod, z in zip(model_states, z_states)
            ], axis=0)
            for z_states in z_states_batches
        ])

        for i, name in enumerate(name_grp):
            save_pickle(
                y_grp[..., i].astype(np.float16),
                f'{output}cnts-super/{name}.pickle'
            )

    print("Prediction saved to cnts-super/.")


def predict_from_saved(
        embs_predict,
        train_output,
        predict_output,
        device='cuda',
        asreference=False,
        n_top=None):

    if asreference:
        raise NotImplementedError("asreference=True is not implemented for NB prediction.")

    print("Loading NB model states and metadata...")

    meta = np.load(f"{train_output}/meta.npz", allow_pickle=True)

    with open(f"{train_output}/model_meta.pkl", "rb") as f:
        model_meta = pickle.load(f)

    names = meta['names']
    embs_mean = meta['embs_mean']
    embs_std = meta['embs_std']

    if n_top is not None:
        if n_top <= 0:
            raise ValueError(f"n_top must be positive, got {n_top}")

        n_top = min(n_top, len(names))
        print(f"Restricting prediction to top {n_top} genes out of {len(names)}.")
        names = names[:n_top]

    print("Normalizing prediction embeddings using training stats...")
    embs_predict = normalize_embs_with_train_stats(
        embs_predict,
        embs_mean,
        embs_std
    )

    model_class_name = model_meta['model_class']
    model_kwargs = model_meta['model_kwargs']

    if model_class_name != 'ForwardSumNBModel':
        raise ValueError(
            f"Expected ForwardSumNBModel, but got {model_class_name}. "
            f"Are you using NB-trained model metadata?"
        )

    model_class = ForwardSumNBModel

    model_list = []
    i = 0

    while True:
        model_path = f"{train_output}states/{i:02d}/model.pt"

        if not os.path.exists(model_path):
            break

        print(f"Loading model: {model_path}")
        model = model_class.load_from_checkpoint(model_path, **model_kwargs)
        model.eval()
        model_list.append(model)

        i += 1

    if len(model_list) == 0:
        raise FileNotFoundError(f"No model checkpoints found under {train_output}states/")

    print(f"Loaded {len(model_list)} model state(s).")

    batch_size_row = 50
    n_batches_row = embs_predict.shape[0] // batch_size_row + 1
    embs_predict_batches = np.array_split(embs_predict, n_batches_row)

    predict(
        model_states=model_list,
        x_batches=embs_predict_batches,
        name_list=names,
        output=predict_output,
        device=device
    )

    print("NB prediction complete.")


def get_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('pref_predict', type=str)
    parser.add_argument('--output_train', type=str, required=True)
    parser.add_argument('--output_predict', type=str, required=True)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--emb_type', type=str, default='hipt_raw')
    parser.add_argument('--n_top', type=int, default=None)

    args = parser.parse_args()
    return args


def main():
    args = get_args()

    pref_predict = args.pref_predict
    emb_type = args.emb_type

    embs_predict = get_predict_data(
        pref_predict=pref_predict,
        emb_type=emb_type
    )

    print("embs_predict's shape is", embs_predict.shape)

    os.makedirs(args.output_predict, exist_ok=True)

    predict_from_saved(
        embs_predict=embs_predict,
        train_output=args.output_train,
        predict_output=args.output_predict,
        device=args.device,
        asreference=False,
        n_top=args.n_top,
    )


if __name__ == '__main__':
    main()