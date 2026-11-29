"""Chargement des datasets .npy ($HDDL_SCRATCH/data/<dataset>/) et sous-ensembles à seed fixe.

Les indices tirés sont sauvegardés : le t-SNE, le suivi kNN et les figures portent toujours sur les mêmes images.
"""
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def data_root() -> Path:
    return Path(os.environ["HDDL_SCRATCH"]) / "data"


def prepare_cifar10(root: Path | None = None) -> Path:
    """Télécharge CIFAR-10 et l'écrit en .npy uint8 (N, 32, 32, 3) + labels uint8."""
    from torchvision.datasets import CIFAR10

    out = (root or data_root()) / "cifar10"
    out.mkdir(parents=True, exist_ok=True)
    for split, train in (("train", True), ("test", False)):
        ds = CIFAR10(root=str(out / "_raw"), train=train, download=True)
        np.save(out / f"x_{split}.npy", np.asarray(ds.data, dtype=np.uint8))
        np.save(out / f"y_{split}.npy", np.asarray(ds.targets, dtype=np.uint8))
    return out


def load_cifar10(name: str = "cifar10", root: Path | None = None) -> dict[str, np.ndarray]:
    """name : dossier dans $HDDL_SCRATCH/data, CIFAR-10 propre ou une copie corrompue (make_noisy_train.py)."""
    d = (root or data_root()) / name
    return {k: np.load(d / f"{k}.npy") for k in ("x_train", "y_train", "x_test", "y_test")}


def holdout_split(n: int = 50000, n_query: int = 5000, seed: int = 0, root: Path | None = None):
    """Sépare le train en (banque, requêtes) pour le suivi kNN pendant l'entraînement. Indices sauvegardés."""
    f = (root or data_root()) / "cifar10" / f"holdout_n{n_query}_seed{seed}.npy"
    if f.exists():
        perm = np.load(f)
    else:
        perm = np.random.RandomState(seed).permutation(n)
        np.save(f, perm)
    return np.sort(perm[n_query:]), np.sort(perm[:n_query])


def make_transform(crop_size: int, crop_scale: tuple[float, float]):
    """Augmentation I-JEPA : recadrage aléatoire seulement (pas de flip ni de couleur, comme la config officielle)."""
    return transforms.Compose([
        transforms.RandomResizedCrop(crop_size, scale=tuple(crop_scale)),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])


class ArrayDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray, transform):
        from PIL import Image

        self.x, self.y, self.transform, self._img = x, y, transform, Image.fromarray

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.transform(self._img(self.x[i])), int(self.y[i])


def train_loader(x, y, cfg: dict, collator) -> DataLoader:
    ds = ArrayDataset(x, y, make_transform(cfg["crop_size"], cfg["crop_scale"]))
    return DataLoader(
        ds, batch_size=cfg["batch_size"], shuffle=True, drop_last=True, collate_fn=collator,
        num_workers=cfg["num_workers"], pin_memory=True, persistent_workers=cfg["num_workers"] > 0)
