"""Télécharge les datasets candidats et les convertit en tableaux uint8 (N, H, W, 3).

Usage : python src/prepare_data.py cifar10 tinyimagenet imagenette
Sortie : $HDDL_SCRATCH/data/<dataset>/{train,test}_{x,y}.npy
Les archives sont supprimées après conversion (le disque est petit).
"""

import io
import os
import pickle
import sys
import tarfile
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

DATA = os.path.join(os.environ.get("HDDL_SCRATCH", ".scratch"), "data")

URLS = {
    "cifar10": "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz",
    "tinyimagenet": "http://cs231n.stanford.edu/tiny-imagenet-200.zip",
    "imagenette": "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz",
}

IMAGENETTE_SIZE = 160  # on garde la version 160 px, recadrée au centre en carré


def download(name):
    os.makedirs(os.path.join(DATA, name), exist_ok=True)
    path = os.path.join(DATA, name, os.path.basename(URLS[name]))
    if not os.path.exists(path):
        print(f"téléchargement {URLS[name]}", flush=True)
        urllib.request.urlretrieve(URLS[name], path + ".part")
        os.rename(path + ".part", path)
    return path


def save(name, split, x, y):
    out = os.path.join(DATA, name)
    np.save(os.path.join(out, f"{split}_x.npy"), x)
    np.save(os.path.join(out, f"{split}_y.npy"), np.asarray(y, dtype=np.int64))
    print(f"{name}/{split}: x {x.shape} y {len(y)} classes {len(set(np.asarray(y).tolist()))}", flush=True)


def square_crop(img, size):
    img = img.convert("RGB")
    w, h = img.size
    s = size / min(w, h)
    img = img.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)
    w, h = img.size
    left, top = (w - size) // 2, (h - size) // 2
    return np.asarray(img.crop((left, top, left + size, top + size)), dtype=np.uint8)


def cifar10():
    path = download("cifar10")
    xs, ys = {"train": [], "test": []}, {"train": [], "test": []}
    with tarfile.open(path) as tar:
        for m in tar.getmembers():
            base = os.path.basename(m.name)
            split = "train" if base.startswith("data_batch") else "test" if base == "test_batch" else None
            if split is None:
                continue
            d = pickle.load(tar.extractfile(m), encoding="bytes")
            xs[split].append(d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1))
            ys[split] += d[b"labels"]
    for split in ("train", "test"):
        save("cifar10", split, np.concatenate(xs[split]), ys[split])
    os.remove(path)


def tinyimagenet():
    path = download("tinyimagenet")
    with zipfile.ZipFile(path) as z:
        wnids = z.read("tiny-imagenet-200/wnids.txt").decode().split()
        cls = {w: i for i, w in enumerate(sorted(wnids))}
        train = [n for n in z.namelist() if n.startswith("tiny-imagenet-200/train/") and n.endswith(".JPEG")]
        ann = z.read("tiny-imagenet-200/val/val_annotations.txt").decode().strip().splitlines()
        val = {f"tiny-imagenet-200/val/images/{l.split()[0]}": cls[l.split()[1]] for l in ann}
        blobs = {n: z.read(n) for n in train + list(val)}

    def load(n):
        return np.asarray(Image.open(io.BytesIO(blobs[n])).convert("RGB"), dtype=np.uint8)

    with ThreadPoolExecutor(8) as ex:
        train = sorted(train)
        save("tinyimagenet", "train", np.stack(list(ex.map(load, train))), [cls[n.split("/")[2]] for n in train])
        names = sorted(val)
        save("tinyimagenet", "test", np.stack(list(ex.map(load, names))), [val[n] for n in names])
    os.remove(path)


def imagenette():
    path = download("imagenette")
    items = {"train": [], "val": []}
    with tarfile.open(path) as tar:
        for m in tar.getmembers():
            parts = m.name.split("/")
            if m.isfile() and len(parts) == 4 and parts[1] in items:
                items[parts[1]].append((parts[2], tar.extractfile(m).read()))
    wnids = sorted({w for w, _ in items["train"]})
    cls = {w: i for i, w in enumerate(wnids)}

    def load(item):
        return square_crop(Image.open(io.BytesIO(item[1])), IMAGENETTE_SIZE)

    with ThreadPoolExecutor(8) as ex:
        for split, out in (("train", "train"), ("val", "test")):
            save("imagenette", out, np.stack(list(ex.map(load, items[split]))), [cls[w] for w, _ in items[split]])
    os.remove(path)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        if os.path.exists(os.path.join(DATA, name, "test_y.npy")):
            print(f"{name}: déjà prêt")
            continue
        globals()[name]()
