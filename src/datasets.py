"""Dataset loading. Files are downloaded to data/ on first use.

load_dataset(name) -> x_train, y_train, x_test, y_test (float32 features, int64 labels from 0).
MNIST and Fashion-MNIST pixels are scaled to [0, 1]; UCIHAR and ISOLET are standardized with training statistics.
"""

import gzip
import os
import urllib.request
import zipfile

import numpy as np

import params

DATA_DIR = str(params.DATA_DIR)
IDX_FILES = (
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz",
)


def download(url, path):
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print(f"Downloading {url}")
    urllib.request.urlretrieve(url, path + ".part")  # renamed only when complete
    os.replace(path + ".part", path)
    return path


def find_file(folder, filename):
    for root, _dirs, files in os.walk(folder):
        for name in files:
            if name.lower() == filename.lower():
                return os.path.join(root, name)
    return None


def standardize(x_train, x_test):
    mean = x_train.mean(axis=0, keepdims=True)
    std = x_train.std(axis=0, keepdims=True)
    std[std < 1e-8] = 1.0
    return ((x_train - mean) / std).astype(np.float32), ((x_test - mean) / std).astype(np.float32)


def read_idx(path, magic):
    with gzip.open(path, "rb") as f:
        if int.from_bytes(f.read(4), "big") != magic:
            raise ValueError(f"not an IDX file: {path}")
        n = int.from_bytes(f.read(4), "big")
        shape = (n,)
        if magic == 2051:
            rows, cols = int.from_bytes(f.read(4), "big"), int.from_bytes(f.read(4), "big")
            shape = (n, rows * cols)
        data = np.frombuffer(f.read(), dtype=np.uint8)
    if data.size != int(np.prod(shape)):
        raise ValueError(f"unexpected size: {path}")
    if magic == 2051:
        return data.reshape(shape).astype(np.float32) / 255.0
    return data.astype(np.int64)


def load_idx(folder, base_url):
    paths = [download(base_url + name, os.path.join(DATA_DIR, folder, name)) for name in IDX_FILES]
    return read_idx(paths[0], 2051), read_idx(paths[1], 2049), read_idx(paths[2], 2051), read_idx(paths[3], 2049)


def load_ucihar():
    folder = os.path.join(DATA_DIR, "ucihar")
    outer_zip = download(
        "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip",
        os.path.join(folder, "ucihar.zip"),
    )
    names = ("X_train.txt", "y_train.txt", "X_test.txt", "y_test.txt")
    if any(find_file(folder, n) is None for n in names):
        with zipfile.ZipFile(outer_zip) as z:
            z.extractall(folder)
        inner_zip = find_file(folder, "UCI HAR Dataset.zip")  # the archive holds a second zip
        if inner_zip is not None and find_file(folder, "X_train.txt") is None:
            with zipfile.ZipFile(inner_zip) as z:
                z.extractall(folder)
    files = [find_file(folder, n) for n in names]
    if any(f is None for f in files):
        raise FileNotFoundError(f"UCI HAR files not found in {folder}")
    x_train, x_test = np.loadtxt(files[0], dtype=np.float32), np.loadtxt(files[2], dtype=np.float32)
    y_train, y_test = np.loadtxt(files[1], dtype=np.int64) - 1, np.loadtxt(files[3], dtype=np.int64) - 1
    return x_train, y_train, x_test, y_test


def load_isolet():
    folder = os.path.join(DATA_DIR, "isolet")
    outer_zip = download("https://archive.ics.uci.edu/static/public/54/isolet.zip", os.path.join(folder, "isolet.zip"))
    out = []
    for name in ("isolet1+2+3+4.data", "isolet5.data"):
        path = os.path.join(folder, name)
        if not os.path.exists(path):
            if find_file(folder, name + ".Z") is None:
                with zipfile.ZipFile(outer_zip) as z:
                    z.extractall(folder)
            try:
                import unlzw3
            except ImportError as e:
                raise ImportError("ISOLET needs the unlzw3 package: pip install unlzw3") from e
            with open(find_file(folder, name + ".Z"), "rb") as f:
                data = unlzw3.unlzw(f.read())
            with open(path + ".part", "wb") as f:
                f.write(data)
            os.replace(path + ".part", path)
        table = np.loadtxt(path, delimiter=",", dtype=np.float32, encoding="latin1")
        out += [table[:, :-1].astype(np.float32), table[:, -1].astype(np.int64) - 1]  # labels 1..26 -> 0..25
    return tuple(out)


LOADERS = {
    "mnist": lambda: load_idx("mnist", "https://storage.googleapis.com/cvdf-datasets/mnist/"),
    "fashion_mnist": lambda: load_idx(
        "fmnist", "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/"
    ),
    "ucihar": load_ucihar,
    "isolet": load_isolet,
}


def load_dataset(name):
    if name not in LOADERS:
        raise ValueError(f"unknown dataset {name}; choose from {sorted(LOADERS)}")
    x_train, y_train, x_test, y_test = LOADERS[name]()
    x_train, x_test = np.asarray(x_train, dtype=np.float32), np.asarray(x_test, dtype=np.float32)
    y_train, y_test = np.asarray(y_train, dtype=np.int64).reshape(-1), np.asarray(y_test, dtype=np.int64).reshape(-1)
    if name in ("ucihar", "isolet"):
        x_train, x_test = standardize(x_train, x_test)
    assert x_train.ndim == 2 and x_train.shape[1] == x_test.shape[1]
    assert len(x_train) == len(y_train) > 0 and len(x_test) == len(y_test) > 0
    print(
        f"{name}: {len(x_train)} training and {len(x_test)} test samples, {x_train.shape[1]} features, "
        f"{len(np.unique(y_train))} classes",
        flush=True,
    )
    return x_train, y_train, x_test, y_test
