"""Steps 1-3 of the pipeline: collect, preprocess and split CIFAR-10.

The official 50,000 training images are split 45,000 / 5,000 (stratified) into
train and validation. The official 10,000 test images are only read by
evaluate.py, once training has finished.
"""
import hashlib
import pickle
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
MD5 = "c58f30108f718f92721af3b95e74349a"
SEED = 42
VAL_SIZE = 5000


def download() -> Path:
    DATA.mkdir(exist_ok=True)
    archive = DATA / "cifar-10-python.tar.gz"
    if not archive.exists():
        print(f"Downloading {URL}")
        urllib.request.urlretrieve(URL, archive)
    digest = hashlib.md5(archive.read_bytes()).hexdigest()
    if digest != MD5:
        raise RuntimeError(f"{archive} is corrupt (md5 {digest}); delete it and retry")
    return archive


def prepare() -> Path:
    """Unpack the archive once into a compact .npz of uint8 NCHW images."""
    cache = DATA / "cifar10.npz"
    if cache.exists():
        return cache
    images, labels = {"train": [], "test": []}, {"train": [], "test": []}
    with tarfile.open(download()) as tar:
        for name in [f"data_batch_{i}" for i in range(1, 6)] + ["test_batch"]:
            batch = pickle.load(tar.extractfile(f"cifar-10-batches-py/{name}"), encoding="bytes")
            part = "test" if name == "test_batch" else "train"
            images[part].append(batch[b"data"].reshape(-1, 3, 32, 32))
            labels[part].extend(batch[b"labels"])
    np.savez(
        cache,
        x_train=np.concatenate(images["train"]), y_train=np.array(labels["train"]),
        x_test=np.concatenate(images["test"]), y_test=np.array(labels["test"]),
    )
    return cache


def load_split(name: str):
    """Return (uint8 images NCHW, int64 labels) for 'train', 'val' or 'test'."""
    with np.load(prepare()) as f:
        if name == "test":
            return f["x_test"], f["y_test"]
        x, y = f["x_train"], f["y_train"]
    train_idx, val_idx = train_test_split(
        np.arange(len(y)), test_size=VAL_SIZE, stratify=y, random_state=SEED)
    idx = {"train": train_idx, "val": val_idx}[name]
    return x[idx], y[idx]


if __name__ == "__main__":
    for split in ("train", "val", "test"):
        x, y = load_split(split)
        print(f"{split:5s} images {x.shape}  per class {np.bincount(y).tolist()}")
