import os
import subprocess
from copy import deepcopy
from datetime import datetime
from time import time
import numpy as np
import torch
from torch.utils.data import DataLoader
import pytorch_lightning as pl
import matplotlib
import matplotlib.pyplot as plt
from utils import load_pickle, save_pickle
from repro_config import md5 as repro_md5, thread_summary


matplotlib.use('Agg')


class MetricTracker(pl.Callback):

    def __init__(self):
        self.collection = []

    def on_train_epoch_end(self, trainer, *args, **kwargs):
        metrics = deepcopy(trainer.logged_metrics)
        self.collection.append(metrics)

    def clean(self):
        keys = [set(e.keys()) for e in self.collection]
        keys = set().union(*keys)
        for elem in self.collection:
            for ke in keys:
                if ke in elem.keys():
                    if isinstance(elem[ke], torch.Tensor):
                        elem[ke] = elem[ke].item()
                else:
                    elem[ke] = float('nan')


def get_model(
        model_class, model_kwargs, dataset, prefix,
        epochs=None, device='cuda', load_saved=False, **kwargs):
    ref_weights_file = prefix + 'ref_model_weights.pth'
    checkpoint_file = prefix + 'model.pt'
    history_file = prefix + 'history.pickle'

    training = (epochs is not None) and (epochs > 0)
    # Continuing an existing checkpoint stacks epochs (and Adam restarts), so it has to be
    # asked for (load_saved / --resume); otherwise refuse rather than train on top of it.
    if training and os.path.exists(checkpoint_file) and not load_saved:
        raise SystemExit(
            f'{checkpoint_file} already exists. Pass --resume to continue training it '
            f'(adds {epochs} epochs; the optimizer restarts), or use a new output directory.')

    resumed = False
    # load model if exists
    if load_saved and os.path.exists(checkpoint_file):
        model = model_class.load_from_checkpoint(checkpoint_file)
        print(f'Model loaded from {checkpoint_file}')
        history = load_pickle(history_file)
        resumed = True
    elif os.path.exists(ref_weights_file):
        model = model_class(**model_kwargs)
        print("Now trying to load the reference weights...")
        model.load_reference_weights(torch.load(ref_weights_file))
        print(f'Weights successfully loaded from {ref_weights_file}')
        history = []
    else:
        model = None
        history = []

    # train model
    if training:
        model, hist, trainer = train_model(
            model=model,
            model_class=model_class, model_kwargs=model_kwargs,
            dataset=dataset, epochs=epochs, device=device,
            **kwargs)
        trainer.save_checkpoint(checkpoint_file)
        print(f'Model saved to {checkpoint_file}')
        history += hist
        save_pickle(history, history_file)
        print(f'History saved to {history_file}')
        plot_history(history, prefix)
        append_training_log(prefix, epochs, len(history), resumed)

    return model


def append_training_log(prefix, epochs, cumulative_epochs, resumed):
    """Append one line per training call to {prefix}training_log.tsv."""
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        commit = subprocess.run(['git', '-C', here, 'rev-parse', '--short', 'HEAD'],
                                capture_output=True, text=True).stdout.strip() or 'nogit'
        dirty = subprocess.run(['git', '-C', here, 'status', '--porcelain', '--untracked-files=no'],
                               capture_output=True, text=True).stdout.strip()
        if commit != 'nogit' and dirty:
            commit += '-dirty'
    except OSError:
        commit = 'nogit'
    log_file = prefix + 'training_log.tsv'
    header = not os.path.exists(log_file)
    with open(log_file, 'a') as file:
        if header:
            file.write('timestamp\tseed\tepochs\tcumulative_epochs\tresumed\tgit_commit\tconda_env'
                       '\trepro_config_md5\tthreads\n')
        file.write('\t'.join([
            datetime.now().isoformat(timespec='seconds'),
            os.environ.get('PL_GLOBAL_SEED', 'unseeded'),  # set by pl.seed_everything
            str(epochs), str(cumulative_epochs), str(resumed), commit,
            os.environ.get('CONDA_DEFAULT_ENV', ''), repro_md5(), thread_summary()]) + '\n')
    print(f'Training logged to {log_file}')


def train_model(
        dataset, batch_size, epochs,
        model=None, model_class=None, model_kwargs={},
        device='cuda'):
    if model is None:
        model = model_class(**model_kwargs)
    dataloader = DataLoader(
            dataset, batch_size=batch_size,
            shuffle=True)
    tracker = MetricTracker()
    device_accelerator_dict = {
            'cuda': 'gpu',
            'cpu': 'cpu'}
    accelerator = device_accelerator_dict[device]
    trainer = pl.Trainer(
            max_epochs=epochs,
            callbacks=[tracker],
            deterministic=True,
            accelerator=accelerator,
            devices=1,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=True)
    model.train()
    t0 = time()
    trainer.fit(model=model, train_dataloaders=dataloader)
    print(int(time() - t0), 'sec')
    tracker.clean()
    history = tracker.collection
    return model, history, trainer


def plot_history(history, prefix):
    plt.figure(figsize=(16, 16))
    groups = set([e.split('_')[-1] for e in history[0].keys()])
    groups = np.sort(list(groups))
    for i, grp in enumerate(groups):
        plt.subplot(len(groups), 1, 1+i)
        for metric in history[0].keys():
            if metric.endswith(grp):
                hist = np.array([e[metric] for e in history])
                hmin, hmax = hist.min(), hist.max()
                label = f'{metric} ({hmin:+013.6f}, {hmax:+013.6f})'
                hist -= hmin
                hist /= hmax + 1e-12
                plt.plot(hist, label=label)
        plt.legend()
        plt.ylim(0, 1)
    outfile = f'{prefix}history.png'
    plt.savefig(outfile, dpi=300)
    plt.close()
    print(outfile)