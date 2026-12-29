import itertools
from PIL import Image
import pickle
import os
import tifffile
import numpy as np
import pandas as pd
import yaml


Image.MAX_IMAGE_PIXELS = None


def mkdir(path):
    dirname = os.path.dirname(path)
    if dirname != '':
        os.makedirs(dirname, exist_ok=True)


def load_image(filename, verbose=True):
    if filename.endswith(('.ome.tif', '.ome.tiff')):
        print("The file is an OME TIFF.")
        with tifffile.TiffFile(filename) as tif:
            img = tif.asarray()
    else:
        img = Image.open(filename)
        img = np.array(img).astype(np.uint8)
        if img.ndim == 3 and img.shape[-1] == 4:
            img = img[..., :3]  # remove alpha channel
    if verbose:
        print(f'Image loaded from {filename}')
    return img

def load_mask(filename, verbose=True):
    mask = load_image(filename, verbose=verbose)
    mask = mask > 0
    if mask.ndim == 3:
        mask = mask.any(2)
    return mask


def save_image(img, filename):
    mkdir(filename)
    Image.fromarray(img).save(filename)
    print(filename)


def read_lines(filename):
    with open(filename, 'r') as file:
        lines = [line.rstrip() for line in file]
    return lines


def read_string(filename):
    return read_lines(filename)[0]


def write_lines(strings, filename):
    mkdir(filename)
    with open(filename, 'w') as file:
        for s in strings:
            file.write(f'{s}\n')
    print(filename)


def write_string(string, filename):
    return write_lines([string], filename)


def save_pickle(x, filename):
    mkdir(filename)
    with open(filename, 'wb') as file:
        pickle.dump(x, file)
    print(filename)


def load_pickle(filename, verbose=True):
    with open(filename, 'rb') as file:
        x = pickle.load(file)
    if verbose:
        print(f'Pickle loaded from {filename}')
    return x


def load_tsv(filename, index=True):
    if index:
        index_col = 0
    else:
        index_col = None
    df = pd.read_csv(filename, sep='\t', header=0, index_col=index_col)
    print(f'Dataframe loaded from {filename}')
    return df

def load_parquet(filename):
    df = pd.read_parquet(filename)
    print(f'Dataframe loaded from {filename}')
    return df

def save_tsv(x, filename, **kwargs):
    mkdir(filename)
    if 'sep' not in kwargs.keys():
        kwargs['sep'] = '\t'
    x.to_csv(filename, **kwargs)
    print(filename)

def save_parquet(x, filename):
    mkdir(filename)
    x.to_parquet(filename)
    print(filename)

def load_yaml(filename, verbose=False):
    with open(filename, 'r') as file:
        content = yaml.safe_load(file)
    if verbose:
        print(f'YAML loaded from {filename}')
    return content


def save_yaml(filename, content):
    with open(filename, 'w') as file:
        yaml.dump(content, file)
    print(file)


def join(x):
    return list(itertools.chain.from_iterable(x))


def get_most_frequent(x):
    # return the most frequent element in array
    uniqs, counts = np.unique(x, return_counts=True)
    return uniqs[counts.argmax()]


def sort_labels(labels, descending=True):
    labels = labels.copy()
    isin = labels >= 0
    labels_uniq, labels[isin], counts = np.unique(
            labels[isin], return_inverse=True, return_counts=True)
    c = counts
    if descending:
        c = c * (-1)
    order = c.argsort()
    rank = order.argsort()
    labels[isin] = rank[labels[isin]]
    return labels, labels_uniq[order]


def load_locs(pref):
    if os.path.isfile(f"{pref}locs.parquet"):
        print("The locs file ends with .parquet")
        locs_df = pd.read_parquet(f"{pref}locs.parquet")
    elif os.path.isfile(f"{pref}locs.tsv"):
        print("The locs file ends with .tsv")
        locs_df = pd.read_csv(f"{pref}locs.tsv", sep="\t", index_col=0)
    else:
        raise ValueError("The locs file is not found")
    return locs_df


def load_cnts(pref):
    if os.path.isfile(f"{pref}cnts.parquet"):
        print("The cnts file ends with .parquet")
        cnts_df = pd.read_parquet(f"{pref}cnts.parquet")
    elif os.path.isfile(f"{pref}cnts.tsv"):
        print("The cnts file ends with .tsv")
        cnts_df = pd.read_csv(f"{pref}cnts.tsv", sep="\t", index_col=0)
    else:
        raise ValueError("The cnts file is not found")
    return cnts_df


def remove_duplicate_locs(locs_df, cnts_df, factor=16):
    locs = np.stack([locs_df["y"], locs_df["x"]], axis=-1)
    locs //= factor
    locs = locs.round().astype(int)
    
    print(f"The locs shape before dropping duplicate is {locs.shape}")
    
    unique_rows, indices, counts = np.unique(
        locs,
        axis=0,
        return_index=True,
        return_counts=True
    )
    
    unique_row_indices = indices[counts == 1]
    unique_row_indices = np.sort(unique_row_indices)
    print(f"The locs shape after dropping duplicate will be ({len(unique_row_indices)}, {locs.shape[1]})")
    
    locs_unique_df = locs_df.iloc[unique_row_indices].copy()
    locs_unique_df["y"] = locs[unique_row_indices, 0]
    locs_unique_df["x"] = locs[unique_row_indices, 1]
    cnts_unique_df = cnts_df.iloc[unique_row_indices].copy()
    return locs_unique_df, cnts_unique_df, unique_row_indices