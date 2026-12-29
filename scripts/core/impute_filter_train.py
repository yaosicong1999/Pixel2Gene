import argparse
import multiprocessing
from os import write
import os.path
from typing import Type
import torch
torch.set_float32_matmul_precision('medium')
from torch.utils.data import Dataset
import pytorch_lightning as pl
from torch.optim import Adam
from torch import nn
import numpy as np
from tqdm import tqdm
from impute_by_basic import get_embeddings
from utils import read_lines, read_string, save_pickle, write_lines, load_mask, load_locs, load_cnts, remove_duplicate_locs

from image import get_disk_mask
from train import get_model as train_load_model
from repro_config import cfg, md5 as repro_md5, current_pools, check_threads, pin_threads
# from reduce_dim import reduce_dim
from visual import plot_matrix, plot_spot_masked_image
import pandas as pd
import pickle


class FeedForward(nn.Module):

    def __init__(
            self, n_inp, n_out,
            activation=None, residual=False):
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


class ELU(nn.Module):

    def __init__(self, alpha, beta):
        super().__init__()
        self.activation = nn.ELU(alpha=alpha, inplace=True)
        self.beta = beta

    def forward(self, x):
        return self.activation(x) + self.beta


class ForwardSumModel(pl.LightningModule):

    def __init__(self, lr, n_inp, n_out, n_ref, true_covet, nn_idx_mat):
        super().__init__()
        self.true_covet = true_covet
        self.pred_covet = None
        self.nn_idx_mat = nn_idx_mat

        self.lr = lr
        self.n_ref = n_ref
        self.net_lat = nn.Sequential(
                FeedForward(n_inp, 256),
                FeedForward(256, 256),
                FeedForward(256, 256),
                FeedForward(256, 256))
        self.net_out = FeedForward(
                256, n_out,
                activation=ELU(alpha=0.01, beta=0.01))
        self.save_hyperparameters()

    def inp_to_lat(self, x):
        return self.net_lat.forward(x)

    def lat_to_out(self, x, indices=None):
        x = self.net_out.forward(x, indices)
        return x

    def forward(self, x, indices=None):
        x = self.inp_to_lat(x)
        x = self.lat_to_out(x, indices)
        return x

    def training_step(self, batch):
        x, y_mean = batch
        y_pred = self.forward(x)
        y_mean_pred = y_pred.mean(-2)
        mse = ((y_mean_pred - y_mean)**2).mean()
        loss = mse
        self.log('rmse', mse**0.5, prog_bar=True)
        return loss

    def configure_optimizers(self):
        optimizer = Adam(self.parameters(), lr=self.lr)
        # optimizer = Adam(self.parameters(), lr=self.lr, weight_decay=1e-4)
        # scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.1)
        # return {
        #     'optimizer': optimizer,
        #     'lr_scheduler': scheduler
        # }
        return optimizer

    def load_reference_weights_old(self, state_dict):
        assert self.n_ref == state_dict['net_out.linear.weight'].shape[0]
        rep_weight = self.net_out.linear.weight.clone()
        rep_bias = self.net_out.linear.bias.clone()
        rep_weight[:self.n_ref, ] = state_dict['net_out.linear.weight']
        rep_bias[:self.n_ref, ] = state_dict['net_out.linear.bias']
        rep_dict = state_dict.copy()
        rep_dict['net_out.linear.weight'] = rep_weight
        rep_dict['net_out.linear.bias'] = rep_bias
        self.load_state_dict(rep_dict, strict=False)
        assert (self.net_out.linear.weight[:self.n_ref,] == state_dict['net_out.linear.weight']).all()
        assert (self.net_out.linear.bias[:self.n_ref,] == state_dict['net_out.linear.bias']).all()

    def load_reference_weights(self, state_dict):
        # Replace weights for all layers before the last layer
        for name, param in self.named_parameters():
            if 'net_out.linear' not in name:  # Skip last layer
                assert param.shape == state_dict[name].shape, f"Shape mismatch for {name}"
                param.data.copy_(state_dict[name])
        # Handle the last layer separately (only update the first n_ref rows)
        assert self.n_ref == state_dict['net_out.linear.weight'].shape[0]
        self.net_out.linear.weight.data[:self.n_ref].copy_(state_dict['net_out.linear.weight'])
        self.net_out.linear.bias.data[:self.n_ref].copy_(state_dict['net_out.linear.bias'])
        # Verify last layer update
        assert (self.net_out.linear.weight[:self.n_ref] == state_dict['net_out.linear.weight']).all().item()
        assert (self.net_out.linear.bias[:self.n_ref] == state_dict['net_out.linear.bias']).all().item()

class ForwardSumNBModel(ForwardSumModel):
    """Loss ablation (--loss nb, revision 1 revision_impute_filter_train_nb.py): the same network with a Softplus output
    (the mean count of each superpixel), a gene-wise NB dispersion theta = exp(log_theta), and the NB negative
    log-likelihood of the raw spot counts given mu = the sum over the spot's superpixels."""

    def __init__(self, lr, n_inp, n_out, n_ref=0, true_covet=None, nn_idx_mat=None):
        super().__init__(lr, n_inp, n_out, n_ref, true_covet, nn_idx_mat)
        self.n_out = n_out
        self.net_out = FeedForward(256, n_out, activation=nn.Softplus())   # NB mean must be positive
        self.log_theta = nn.Parameter(torch.zeros(n_out))                  # gene-wise dispersion
        self.save_hyperparameters()

    def nb_nll_loss(self, y_true, mu, eps=1e-8):
        y_true = y_true.float()
        mu = mu.float() + eps
        theta = torch.exp(self.log_theta).view(1, -1) + eps
        probs = mu / (theta + mu)
        nb = torch.distributions.NegativeBinomial(total_count=theta, probs=probs)
        return -nb.log_prob(y_true).mean()

    def training_step(self, batch):
        x, y = batch
        mu = self.forward(x).sum(-2)          # expected spot count: sum over the spot's superpixels
        loss = self.nb_nll_loss(y_true=y, mu=mu)
        with torch.no_grad():
            rmse = ((mu - y) ** 2).mean() ** 0.5
        self.log('nb_nll', loss, prog_bar=True)
        self.log('rmse', rmse, prog_bar=True)
        return loss


class SpotDataset(Dataset):

    def __init__(self, x_all, y, locs, radius):
        super().__init__()

        print("In Lazy SpotDataset: embs_train's shape is", x_all.shape)
        print("In Lazy SpotDataset: cnts_train's shape is", y.shape)
        print("In Lazy SpotDataset: locs_train's shape is", locs.shape)

        self.x_all = x_all
        self.y = y
        self.locs = locs.astype(int)
        self.radius = radius
        self.mask = get_disk_mask(radius)

        shape = np.array(self.mask.shape)
        self.center = shape // 2
        self.r = np.stack([-self.center, shape - self.center], -1)

        # keep only locs where full patch is inside image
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
        y = self.y[idx].astype(np.float32)

        return x, y


def get_patches_flat(img, locs, mask):
    shape = np.array(mask.shape)
    center = shape // 2
    r = np.stack([-center, shape-center], -1)  # offset
    x_list = []
    for s in locs:
        patch = img[
                s[0]+r[0][0]:s[0]+r[0][1],
                s[1]+r[1][0]:s[1]+r[1][1]]
        if mask.all():
            x = patch
        else:
            x = patch[mask]
        x_list.append(x)
    x_list = np.stack(x_list)
    return x_list

def get_model_kwargs(kwargs):
    return get_model(**kwargs)

def get_model(
        x, y, locs, radius, prefix, batch_size, epochs, lr,
        load_saved=False, device='cuda', asreference=False, n_ref=0, model_class=None):
    print('x:', x.shape, ', y:', y.shape)

    nn_idx_mat = None
    true_covet = None

    if asreference:
        prefix = prefix + 'ref_'
    dataset = SpotDataset(x, y, locs, radius)
    model = train_load_model(
            model_class=model_class or ForwardSumModel,
            model_kwargs=dict(
                n_inp=x.shape[-1],
                n_out=y.shape[-1],
                n_ref=n_ref,
                lr=lr,
                nn_idx_mat=nn_idx_mat,
                true_covet=true_covet
            ),
            dataset=dataset, prefix=prefix,
            batch_size=batch_size, epochs=epochs,
            load_saved=load_saved, device=device)
    model.eval()
    if asreference:
        torch.save(model.state_dict(), prefix + 'model_weights.pth')
    if device == 'cuda':
        torch.cuda.empty_cache()
    return model, dataset


def normalize_cnts(cnts):
    cnts = cnts.astype(np.float32, copy=True)
    cnts_min = cnts.min(0)
    cnts_max = cnts.max(0)
    cnts -= cnts_min
    cnts /= (cnts_max - cnts_min) + 1e-12

    return cnts, cnts_min, cnts_max


def normalize_embs_only(embs):
    # --loss nb (as revision 1): z-score each feature over the image; predict applies the same training mean and std
    embs = embs.astype(np.float32, copy=True)
    embs_mean = np.nanmean(embs, (0, 1))
    embs_std = np.nanstd(embs, (0, 1))
    embs -= embs_mean
    embs /= embs_std + 1e-12
    return embs, (embs_mean, embs_std)


LR_DEFAULTS = {'mse': (1e-4, 1e-5, 1e-6), 'nb': (1e-5, 5e-6, 1e-6)}   # n < 10,000 | otherwise | n >= 500,000


def default_lr(n, loss='mse'):
    small, mid, large = LR_DEFAULTS[loss]
    return small if n < 10000 else large if n >= 500000 else mid


def show_results(x, names, prefix):
    for name in ['CD19', 'MS4A1', 'ERBB2', 'GNAS']:
        if name in names:
            idx = np.where(names == name)[0][0]
            plot_matrix(x[..., idx], prefix+name+'.png')


def predict_single_out(model, z, indices, names, y_range):
    z = torch.tensor(z, device=model.device)
    y = model.lat_to_out(z, indices=indices)
    y = y.cpu().detach().numpy()
    # y[y < 0.01] = 0.0
    # y[y > 1.0] = 1.0
    y *= y_range[:, 1] - y_range[:, 0]
    y += y_range[:, 0]
    return y


def predict_single_lat(model, x):
    x = torch.tensor(x, device=model.device)
    z = model.inp_to_lat(x)
    z = z.cpu().detach().numpy()
    return z


def predict(
        model_states, x_batches, name_list, y_range, output,
        device='cuda'):

    # states: different initial values for training
    # batches: subsets of observations
    # groups: subsets outcomes

    batch_size_outcome = 100

    model_states = [mod.to(device) for mod in model_states]

    # get features of second last layer
    z_states_batches = [
            [predict_single_lat(mod, x_bat) for mod in model_states]
            for x_bat in x_batches]
    z_point = np.concatenate([
        np.median(z_states, 0)
        for z_states in z_states_batches])
    z_dict = dict(cls=z_point.transpose(2, 0, 1))
    save_pickle(
            z_dict,
            output+'embeddings-gene.pickle')
    del z_point

    # predict and save y by batches in outcome dimension
    idx_list = np.arange(len(name_list))
    n_groups_outcome = len(idx_list) // batch_size_outcome + 1
    idx_groups = np.array_split(idx_list, n_groups_outcome)
    for idx_grp in idx_groups:
        name_grp = name_list[idx_grp]
        y_ran = y_range[idx_grp]
        y_grp = np.concatenate([
            np.median([
                predict_single_out(mod, z, idx_grp, name_grp, y_ran)
                for mod, z in zip(model_states, z_states)], 0)
            for z_states in z_states_batches])
        for i, name in enumerate(name_grp):
            save_pickle(y_grp[..., i].astype(np.float16), f'{output}cnts-super/{name}.pickle')


def impute(
        embs_train, cnts_train, locs_train, radius,
        epochs, batch_size, output, lr=None,
        n_states=1, load_saved=False, device='cuda', n_jobs=1, asreference=False, n_ref=0, loss='mse'):

    names = cnts_train.columns
    cnts_train = cnts_train.astype('float32').to_numpy()
    extra_meta = {}
    if loss == 'nb':
        # raw counts (no min-max); z-scored embeddings (as revision 1). Saved range [0, mask_size] makes predict's
        # y * (max - min) / mask_size + min the identity, so predictions stay mu per superpixel.
        embs_train, (embs_mean, embs_std) = normalize_embs_only(embs_train)
        extra_meta = {'embs_mean': embs_mean.astype(np.float32), 'embs_std': embs_std.astype(np.float32)}
        model_class, model_class_name = ForwardSumNBModel, 'ForwardSumNBModel'
    else:
        cnts_train, cnts_train_min, cnts_train_max = normalize_cnts(cnts_train)
        model_class, model_class_name = ForwardSumModel, 'ForwardSumModel'
    print(f"loss {loss}: model {model_class_name}")

    if lr is None:
        print("the lr input is None, using default lr")
        lr = default_lr(cnts_train.shape[0], loss)
        print(f"the default lr is {lr} for {cnts_train.shape[0]} samples")
    else:
        print("there is an lr input, using the input lr")
        
    kwargs_list = [
            dict(
                x=embs_train, y=cnts_train, locs=locs_train, radius=radius,
                batch_size=batch_size, epochs=epochs, lr=lr,
                prefix=f'{output}states/{i:02d}/',
                load_saved=load_saved, device=device, asreference=asreference, n_ref=n_ref,
                model_class=model_class)
            for i in range(n_states)]

    if n_jobs is None or n_jobs < 1:
        n_jobs = n_states
    if n_jobs == 1:
        out_list = [get_model_kwargs(kwargs) for kwargs in kwargs_list]
    else:
        with multiprocessing.Pool(processes=n_jobs) as pool:
            out_list = pool.map(get_model_kwargs, kwargs_list)

    model_list = [out[0] for out in out_list]
    mask_size = out_list[0][1].mask.sum()
    if loss == 'nb':
        cnts_train_min = np.zeros(cnts_train.shape[1], np.float32)
        cnts_train_max = np.full(cnts_train.shape[1], mask_size, np.float32)

    # Save metadata
    meta = {
        'names': names.tolist(),
        'cnts_min': cnts_train_min,
        'cnts_max': cnts_train_max,
        'mask_size': mask_size,
        **extra_meta,
        'model_class': model_class_name,
        'loss': loss,
        'model_kwargs': {
            'n_inp': embs_train.shape[-1],
            'n_out': cnts_train.shape[-1],
            'n_ref': n_ref,
            'lr': lr
        }
    }
    arrays = ['names', 'cnts_min', 'cnts_max', 'mask_size', 'embs_mean', 'embs_std']
    np.savez(f"{output}/meta.npz", **{k: v for k, v in meta.items() if k in arrays})
    with open(f"{output}/model_meta.pkl", "wb") as f:
        pickle.dump({k: v for k, v in meta.items() if k not in arrays}, f)

    print("Training complete and models/metadata saved.")    
    

def predict_from_saved(embs_test, output, device='cuda', asreference=False):
    if not asreference:
        print("asreference is False, loading model states and metadata...") 
        meta = np.load(f"{output}/meta.npz", allow_pickle=True)
        with open(f"{output}/model_meta.pkl", "rb") as f:
            model_meta = pickle.load(f)

        names = meta['names']
        cnts_train_min = meta['cnts_min']
        cnts_train_max = meta['cnts_max']
        mask_size = meta['mask_size']
        cnts_train_range = np.stack([cnts_train_min, cnts_train_max], -1) / mask_size

        model_class_name = model_meta['model_class']
        model_kwargs = model_meta['model_kwargs']

        # Get class object from name
        model_class = {'ForwardSumModel': ForwardSumModel, 'ForwardSumNBModel': ForwardSumNBModel}[model_class_name]
        if 'embs_mean' in meta.files:
            embs_test = (embs_test - meta['embs_mean']) / (meta['embs_std'] + 1e-12)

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

        batch_size_row = 50
        n_batches_row = embs_test.shape[0] // batch_size_row + 1
        embs_test_batches = np.array_split(embs_test, n_batches_row)

        predict(
            model_states=model_list, x_batches=embs_test_batches,
            name_list=names, y_range=cnts_train_range,
            output=output, device=device)

        print("Prediction complete.")
        

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('pref_train', type=str)
    parser.add_argument('pref_ref', type=str, nargs='?', default=None)
    parser.add_argument('--output_train', type=str)
    parser.add_argument('--mask_train', type=str, default=None)
    parser.add_argument('--epochs', type=int, default=None) 
    parser.add_argument('--n_states', type=int, default=1)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--n-jobs', type=int, default=1)
    parser.add_argument('--lr', type=float, default=None)
    parser.add_argument('--seed', type=int, default=cfg('SEED_TRAINING'),
                        help='Seeds weight init and DataLoader shuffling (pl.seed_everything). run_train_kfolds.sh '
                             'passes SEED_TRAINING*100+fold (repro_config.sh); the default is SEED_TRAINING')
    parser.add_argument('--resume', action='store_true',
                        help='Continue training an existing model.pt (adds --epochs; Adam restarts)')
    parser.add_argument('--load_saved', action='store_true',
                        help='Deprecated and ignored; use --resume')
    parser.add_argument('--emb_type', type=str, default='hipt',
                        choices=['hipt', 'uni', 'virchow2', 'hipt_raw', 'uni_tile', 'virchow2_tile', 'hipt_smooth', 'uni_pca', 'uni_pca_gene_pca'],
                        help='features (impute_by_basic.EMB_FILES): hipt, uni, virchow2 = extract_features.py --encoder; hipt_raw, '
                             'uni_tile, virchow2_tile = the same under earlier file names; hipt_smooth = smoothed HIPT')
    parser.add_argument('--loss', type=str, default='mse', choices=['mse', 'nb'],
                        help='mse: min-max counts, MSE of the patch mean (the method). nb: ablation (letter R2#1), raw counts, '
                             'NB likelihood of the patch sum, z-scored embeddings, NB lr defaults (revision 1 *_nb.py)')
    parser.add_argument('--dry_run', action='store_true',
                        help='load all inputs, build the training dataset and exit (no training, nothing saved but train-gene-names.txt)')
    args = parser.parse_args()
    return args


def main():
    args = get_args()
    if args.load_saved:
        print('WARNING: --load_saved is ignored; pass --resume to continue an existing model.')
    # Weight init and DataLoader shuffling are otherwise unseeded (random per process).
    pl.seed_everything(args.seed, workers=True)
    check_threads(current_pools())   # thread variables = P2G_THREADS
    print(f'seed {args.seed}; repro_config.sh md5 {repro_md5()}')
    pin_threads()   # after all imports: thread pools of this process = repro_config.sh (also in training_log.tsv)
    pref_train = args.pref_train
    emb_type = args.emb_type
    output_train = args.output_train   
    
    """loading radius"""
    factor = 16
    radius = int(read_string(f'{pref_train}radius.txt'))
    print("radius before factoring is", radius)
    radius = radius / factor
    print("radius after factoring is", radius)

    """loading train data"""
    gene_names = read_lines(f'{pref_train}gene-names.txt')
    embs_train = get_embeddings(f'{pref_train}', emb_type=emb_type)
    locs_train = load_locs(pref_train)   
    cnts_train = load_cnts(pref_train)
    print((locs_train.index == cnts_train.index).all())
    print(f"The number of locs before removing duplicates is {locs_train.shape}")
    locs_train, cnts_train, _ = remove_duplicate_locs(locs_train, cnts_train)
    print(f"The number of locs after removing duplicates is {locs_train.shape}")
    cnts_train = cnts_train[gene_names]
    write_lines(gene_names, f'{output_train}train-gene-names.txt')
    print("cnts_train's shape is", cnts_train.shape)
    print("embs_train's shape is", embs_train.shape)
    print("locs_train's shape is", locs_train.shape)
    locs_train = np.stack([locs_train['y'], locs_train['x']], -1)
    print(f"the range of the locs_train's x coordinate is from {locs_train[:, 0].min()} to {locs_train[:, 0].max()}")
    print(f"the range of the locs_train's y coordinate is from {locs_train[:, 1].min()} to {locs_train[:, 1].max()}")
    print(f"the radius is {radius}")
    
    mask_train = args.mask_train
    if mask_train is not None:
        print("mask_train is provided, filtering steps will be applied...")
        mask_train = load_mask(mask_train)
        assert mask_train.shape[0] == embs_train.shape[0]
        assert mask_train.shape[1] == embs_train.shape[1]
        filter_ind = mask_train[locs_train[:, 0], locs_train[:, 1]] # get the mask indices for locs_train based on mask
        locs_train = locs_train[filter_ind] # filtering locs_train based on mask
        cnts_train = cnts_train[filter_ind] # filtering cnts_train based on mask
        print("cnts_train's shape is", cnts_train.shape, "after filtering")
        print("locs_train's shape is", locs_train.shape, "after filtering")
    else:
        print("mask_train is not provided, skipping masking steps...") 

    ## imputing
    n_train = cnts_train.shape[0]
    batch_size = min(128, n_train // 16)
    if args.dry_run:
        y = cnts_train.astype('float32').to_numpy()
        if args.loss == 'mse':
            y, y_min, y_max = normalize_cnts(y)
        else:
            embs_train, _ = normalize_embs_only(embs_train)
        dataset = SpotDataset(embs_train, y, locs_train, radius)
        x0, y0 = dataset[0]
        lr = args.lr if args.lr is not None else default_lr(n_train, args.loss)
        print(f"loss {args.loss}")
        print(f"DRY RUN OK: embeddings {embs_train.shape}, genes {y.shape[1]}, training bins {n_train} "
              f"(dataset {len(dataset)}), batch size {batch_size}, steps/epoch {int(np.ceil(len(dataset) / batch_size))}, "
              f"lr {lr}, sample x {x0.shape}, y {y0.shape}, y range [{y.min():.3g}, {y.max():.3g}]")
        return
    print("start imputing...")
    os.makedirs(output_train, exist_ok=True)
    impute(
        embs_train=embs_train, cnts_train=cnts_train, locs_train=locs_train,
        radius=radius,
        epochs=args.epochs, batch_size=batch_size,
        n_states=args.n_states, output=output_train, lr=args.lr,
        load_saved=args.resume,
        device=args.device, n_jobs=args.n_jobs, n_ref=0,
        asreference=False, loss=args.loss)
    
if __name__ == '__main__':
    # torch.multiprocessing.set_start_method('spawn')
    main()