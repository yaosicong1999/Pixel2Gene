import argparse
import multiprocessing
import os
import os.path
import pickle

import numpy as np
import pandas as pd
import torch
torch.set_float32_matmul_precision('medium')

from torch import nn
from torch.optim import Adam
from torch.utils.data import Dataset
import pytorch_lightning as pl

from impute_by_basic import get_embeddings
from utils import (
    read_lines,
    read_string,
    save_pickle,
    write_lines,
    load_mask,
    load_locs,
    load_cnts,
    remove_duplicate_locs,
)
from image import get_disk_mask
from train import get_model as train_load_model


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

        self.true_covet = true_covet
        self.pred_covet = None
        self.nn_idx_mat = nn_idx_mat

        self.lr = lr
        self.n_ref = n_ref
        self.n_out = n_out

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

        # Gene-wise dispersion theta > 0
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

    def nb_nll_loss(self, y_true, mu, eps=1e-8):
        """
        y_true: raw counts, shape [B, G]
        mu: predicted mean counts, shape [B, G]
        """

        y_true = y_true.float()
        mu = mu.float() + eps

        theta = torch.exp(self.log_theta).view(1, -1) + eps
        probs = mu / (theta + mu)

        nb = torch.distributions.NegativeBinomial(
            total_count=theta,
            probs=probs
        )

        loss = -nb.log_prob(y_true).mean()
        return loss

    def training_step(self, batch):
        x, y = batch

        # y_pred_patch: [B, patch_pixels, genes]
        y_pred_patch = self.forward(x)

        # Expected spot-level count
        mu = y_pred_patch.sum(-2)

        loss = self.nb_nll_loss(y_true=y, mu=mu)

        with torch.no_grad():
            rmse = ((mu - y) ** 2).mean() ** 0.5
            mean_theta = torch.exp(self.log_theta).mean()

        self.log('nb_nll', loss, prog_bar=True)
        self.log('rmse_raw', rmse, prog_bar=True)
        self.log('theta_mean', mean_theta, prog_bar=False)

        return loss

    def configure_optimizers(self):
        return Adam(self.parameters(), lr=self.lr)

    def load_reference_weights(self, state_dict):
        for name, param in self.named_parameters():
            if 'net_out.linear' not in name and 'log_theta' not in name:
                assert param.shape == state_dict[name].shape, f"Shape mismatch for {name}"
                param.data.copy_(state_dict[name])

        assert self.n_ref == state_dict['net_out.linear.weight'].shape[0]

        self.net_out.linear.weight.data[:self.n_ref].copy_(
            state_dict['net_out.linear.weight']
        )
        self.net_out.linear.bias.data[:self.n_ref].copy_(
            state_dict['net_out.linear.bias']
        )


class SpotDataset(Dataset):

    def __init__(self, x_all, y, locs, radius):
        super().__init__()

        print("In SpotDataset: embs_train's shape is", x_all.shape)
        print("In SpotDataset: cnts_train's shape is", y.shape)
        print("In SpotDataset: locs_train's shape is", locs.shape)

        self.x_all = x_all
        self.y = y
        self.locs = locs.astype(int)
        self.radius = radius
        self.mask = get_disk_mask(radius)

        shape = np.array(self.mask.shape)
        self.center = shape // 2
        self.r = np.stack([-self.center, shape - self.center], -1)

        H, W = x_all.shape[:2]

        y0 = self.locs[:, 0] + self.r[0][0]
        y1 = self.locs[:, 0] + self.r[0][1]
        x0 = self.locs[:, 1] + self.r[1][0]
        x1 = self.locs[:, 1] + self.r[1][1]

        isin = (y0 >= 0) & (y1 <= H) & (x0 >= 0) & (x1 <= W)

        self.locs = self.locs[isin]
        self.y = self.y[isin]

        print("After patch-boundary filtering:")
        print("x samples:", len(self.locs))
        print("y shape:", self.y.shape)

    def __len__(self):
        return len(self.locs)

    def __getitem__(self, idx):
        s = self.locs[idx]

        patch = self.x_all[
            s[0] + self.r[0][0]: s[0] + self.r[0][1],
            s[1] + self.r[1][0]: s[1] + self.r[1][1],
        ]

        if self.mask.all():
            x = patch
        else:
            x = patch[self.mask]

        if x.ndim > 2:
            x = x.reshape(np.prod(x.shape[:-1]), x.shape[-1])

        x = x.astype(np.float32)

        # raw counts for NB loss
        y = self.y[idx].astype(np.float32)

        return x, y


def normalize_embs_only(embs):
    embs = embs.copy()

    embs_mean = np.nanmean(embs, (0, 1))
    embs_std = np.nanstd(embs, (0, 1))

    embs -= embs_mean
    embs /= embs_std + 1e-12

    return embs, (embs_mean, embs_std)


def get_model_kwargs(kwargs):
    return get_model(**kwargs)


def get_model(
        x,
        y,
        locs,
        radius,
        prefix,
        batch_size,
        epochs,
        lr,
        load_saved=False,
        device='cuda',
        asreference=False,
        n_ref=0):

    print('x:', x.shape, ', y:', y.shape)

    x = x.copy()

    nn_idx_mat = None
    true_covet = None

    if asreference:
        prefix = prefix + 'ref_'

    dataset = SpotDataset(x, y, locs, radius)

    model = train_load_model(
        model_class=ForwardSumNBModel,
        model_kwargs=dict(
            n_inp=x.shape[-1],
            n_out=y.shape[-1],
            n_ref=n_ref,
            lr=lr,
            nn_idx_mat=nn_idx_mat,
            true_covet=true_covet,
        ),
        dataset=dataset,
        prefix=prefix,
        batch_size=batch_size,
        epochs=epochs,
        load_saved=load_saved,
        device=device,
    )

    model.eval()

    if asreference:
        torch.save(model.state_dict(), prefix + 'model_weights.pth')

    if device.startswith('cuda'):
        torch.cuda.empty_cache()

    return model, dataset


def predict_single_out(model, z, indices, names=None, y_range=None):
    z = torch.tensor(z, device=model.device)
    y = model.lat_to_out(z, indices=indices)
    y = y.cpu().detach().numpy()

    # NB version: no min-max inverse transform
    return y


def predict_single_lat(model, x):
    x = torch.tensor(x, device=model.device)
    z = model.inp_to_lat(x)
    z = z.cpu().detach().numpy()
    return z


def predict(
        model_states,
        x_batches,
        name_list,
        y_range,
        output,
        device='cuda'):

    batch_size_outcome = 100
    model_states = [mod.to(device) for mod in model_states]

    z_states_batches = [
        [predict_single_lat(mod, x_bat) for mod in model_states]
        for x_bat in x_batches
    ]

    z_point = np.concatenate([
        np.median(z_states, 0)
        for z_states in z_states_batches
    ])

    z_dict = dict(cls=z_point.transpose(2, 0, 1))
    save_pickle(z_dict, output + 'embeddings-gene.pickle')
    del z_point

    os.makedirs(output + 'cnts-super/', exist_ok=True)

    idx_list = np.arange(len(name_list))
    n_groups_outcome = len(idx_list) // batch_size_outcome + 1
    idx_groups = np.array_split(idx_list, n_groups_outcome)

    for idx_grp in idx_groups:
        if len(idx_grp) == 0:
            continue

        name_grp = name_list[idx_grp]

        y_grp = np.concatenate([
            np.median([
                predict_single_out(mod, z, idx_grp, name_grp, y_range)
                for mod, z in zip(model_states, z_states)
            ], 0)
            for z_states in z_states_batches
        ])

        for i, name in enumerate(name_grp):
            save_pickle(
                y_grp[..., i].astype(np.float16),
                f'{output}cnts-super/{name}.pickle'
            )


def impute(
        embs_train,
        cnts_train,
        locs_train,
        radius,
        epochs,
        batch_size,
        output,
        lr=None,
        n_states=1,
        load_saved=False,
        device='cuda',
        n_jobs=1,
        asreference=False,
        n_ref=0):

    names = cnts_train.columns

    # Normalize embeddings only
    embs_train, (embs_mean, embs_std) = normalize_embs_only(embs_train)

    # NB loss needs raw counts
    cnts_train = cnts_train.astype('float32').to_numpy()

    if lr is None:
        print("lr input is None, using default lr for NB loss")
        if cnts_train.shape[0] < 10000:
            lr = 1e-5
        elif cnts_train.shape[0] >= 500000:
            lr = 1e-6
        else:
            lr = 5e-6

        print(f"the default lr is {lr} for {cnts_train.shape[0]} samples")
    else:
        print("there is an lr input, using the input lr")

    os.makedirs(output, exist_ok=True)
    os.makedirs(f'{output}states/', exist_ok=True)

    kwargs_list = [
        dict(
            x=embs_train,
            y=cnts_train,
            locs=locs_train,
            radius=radius,
            batch_size=batch_size,
            epochs=epochs,
            lr=lr,
            prefix=f'{output}states/{i:02d}/',
            load_saved=load_saved,
            device=device,
            asreference=asreference,
            n_ref=n_ref,
        )
        for i in range(n_states)
    ]

    if n_jobs is None or n_jobs < 1:
        n_jobs = n_states

    if n_jobs == 1:
        out_list = [get_model_kwargs(kwargs) for kwargs in kwargs_list]
    else:
        with multiprocessing.Pool(processes=n_jobs) as pool:
            out_list = pool.map(get_model_kwargs, kwargs_list)

    model_list = [out[0] for out in out_list]

    meta = {
        'names': names.tolist(),
        'embs_mean': embs_mean,
        'embs_std': embs_std,
        'mask_size': out_list[0][1].mask.sum(),
        'model_class': 'ForwardSumNBModel',
        'model_kwargs': {
            'n_inp': embs_train.shape[-1],
            'n_out': cnts_train.shape[-1],
            'n_ref': n_ref,
            'lr': lr,
            'nn_idx_mat': None,
            'true_covet': None,
        },
    }

    np.savez(
        f"{output}/meta.npz",
        names=np.array(meta['names']),
        embs_mean=meta['embs_mean'],
        embs_std=meta['embs_std'],
        mask_size=meta['mask_size'],
    )

    with open(f"{output}/model_meta.pkl", "wb") as f:
        pickle.dump(
            {
                'model_class': meta['model_class'],
                'model_kwargs': meta['model_kwargs'],
            },
            f
        )

    print("NB training complete and models/metadata saved.")


def predict_from_saved(embs_test, output, device='cuda', asreference=False):
    if asreference:
        print("asreference=True is not implemented for predict_from_saved.")
        return

    print("asreference is False, loading NB model states and metadata...")

    meta = np.load(f"{output}/meta.npz", allow_pickle=True)

    with open(f"{output}/model_meta.pkl", "rb") as f:
        model_meta = pickle.load(f)

    names = meta['names']
    embs_mean = meta['embs_mean']
    embs_std = meta['embs_std']

    # Apply the same embedding normalization
    embs_test = embs_test.copy()
    embs_test -= embs_mean
    embs_test /= embs_std + 1e-12

    model_class_name = model_meta['model_class']
    model_kwargs = model_meta['model_kwargs']

    if model_class_name == 'ForwardSumNBModel':
        model_class = ForwardSumNBModel
    else:
        raise ValueError(f"Unknown model class: {model_class_name}")

    model_list = []
    i = 0

    while True:
        model_path = f"{output}states/{i:02d}/model.pt"

        if not os.path.exists(model_path):
            break

        model = model_class.load_from_checkpoint(model_path, **model_kwargs)
        model.eval()
        model_list.append(model)
        i += 1

    if len(model_list) == 0:
        raise FileNotFoundError(f"No model checkpoints found under {output}states/")

    batch_size_row = 50
    n_batches_row = embs_test.shape[0] // batch_size_row + 1
    embs_test_batches = np.array_split(embs_test, n_batches_row)

    predict(
        model_states=model_list,
        x_batches=embs_test_batches,
        name_list=names,
        y_range=None,
        output=output,
        device=device,
    )

    print("NB prediction complete.")


def get_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('pref_train', type=str)
    parser.add_argument('pref_ref', type=str, nargs='?', default=None)

    parser.add_argument('--output_train', type=str, required=True)
    parser.add_argument('--mask_train', type=str, default=None)

    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--n_states', type=int, default=1)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--n-jobs', type=int, default=1)
    parser.add_argument('--lr', type=float, default=None)
    parser.add_argument('--seed', type=int, default=0,
                        help='Seeds weight init and DataLoader shuffling (pl.seed_everything)')
    parser.add_argument('--resume', action='store_true',
                        help='Continue training an existing model.pt (adds --epochs; Adam restarts)')
    parser.add_argument('--load_saved', action='store_true',
                        help='Deprecated and ignored; use --resume')

    parser.add_argument(
        '--emb_type',
        type=str,
        default='uni',
        choices=[
            'hipt',
            'hipt_raw',
            'virchow2',
            'uni',
            'uni_pca',
            'uni_pca_gene_pca',
        ],
    )

    args = parser.parse_args()
    return args


def main():
    args = get_args()
    if args.load_saved:
        print('WARNING: --load_saved is ignored; pass --resume to continue an existing model.')
    # Weight init and DataLoader shuffling are otherwise unseeded (random per process).
    pl.seed_everything(args.seed, workers=True)

    pref_train = args.pref_train
    emb_type = args.emb_type
    output_train = args.output_train

    factor = 16
    radius = int(read_string(f'{pref_train}radius.txt'))

    print("radius before factoring is", radius)
    radius = radius / factor
    print("radius after factoring is", radius)

    gene_names = read_lines(f'{pref_train}gene-names.txt')

    embs_train = get_embeddings(f'{pref_train}', emb_type=emb_type)
    locs_train = load_locs(pref_train)
    cnts_train = load_cnts(pref_train)

    print("locs index matches cnts index:")
    print((locs_train.index == cnts_train.index).all())

    print(f"The number of locs before removing duplicates is {locs_train.shape}")
    locs_train, cnts_train, _ = remove_duplicate_locs(locs_train, cnts_train)
    print(f"The number of locs after removing duplicates is {locs_train.shape}")

    cnts_train = cnts_train[gene_names]

    os.makedirs(output_train, exist_ok=True)
    write_lines(gene_names, f'{output_train}train-gene-names.txt')

    print("cnts_train's shape is", cnts_train.shape)
    print("embs_train's shape is", embs_train.shape)
    print("locs_train's shape is", locs_train.shape)

    locs_train = np.stack([locs_train['y'], locs_train['x']], -1)

    print(
        f"the range of locs_train[:, 0] is from "
        f"{locs_train[:, 0].min()} to {locs_train[:, 0].max()}"
    )
    print(
        f"the range of locs_train[:, 1] is from "
        f"{locs_train[:, 1].min()} to {locs_train[:, 1].max()}"
    )
    print(f"the radius is {radius}")

    mask_train = args.mask_train

    if mask_train is not None:
        print("mask_train is provided, filtering steps will be applied...")

        mask_train = load_mask(mask_train)

        assert mask_train.shape[0] == embs_train.shape[0]
        assert mask_train.shape[1] == embs_train.shape[1]

        filter_ind = mask_train[locs_train[:, 0], locs_train[:, 1]]

        locs_train = locs_train[filter_ind]
        cnts_train = cnts_train[filter_ind]

        print("cnts_train's shape is", cnts_train.shape, "after filtering")
        print("locs_train's shape is", locs_train.shape, "after filtering")

    else:
        print("mask_train is not provided, skipping masking steps...")

    n_train = cnts_train.shape[0]
    batch_size = min(128, max(1, n_train // 16))

    print("batch_size is", batch_size)
    print("start NB imputing...")

    impute(
        embs_train=embs_train,
        cnts_train=cnts_train,
        locs_train=locs_train,
        radius=radius,
        epochs=args.epochs,
        batch_size=batch_size,
        n_states=args.n_states,
        output=output_train,
        lr=args.lr,
        load_saved=args.resume,
        device=args.device,
        n_jobs=args.n_jobs,
        n_ref=0,
        asreference=False,
    )


if __name__ == '__main__':
    main()