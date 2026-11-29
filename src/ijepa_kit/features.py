"""Extraction des features d'un backbone gelé, avec cache sur disque.

Clé du cache : checkpoint, dataset, split, corruption, sévérité, seed.
On extrait une fois, ensuite kNN, probe, CKA et t-SNE relisent le cache.
"""
import os
from pathlib import Path

import numpy as np
import torch

from .data import CIFAR10_MEAN, CIFAR10_STD
from .models import pooled_features


@torch.no_grad()
def extract_features(encoder, x_uint8: np.ndarray, device="cuda", batch_size: int = 1000) -> torch.Tensor:
    """x_uint8 : (N, H, W, 3). Retourne (N, D) float32 sur le CPU. L'encodeur est remis dans son mode d'origine."""
    was_training = encoder.training
    encoder.eval()
    mean = torch.tensor(CIFAR10_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR10_STD, device=device).view(1, 3, 1, 1)
    out = []
    for i in range(0, len(x_uint8), batch_size):
        x = torch.from_numpy(x_uint8[i:i + batch_size]).to(device).permute(0, 3, 1, 2).float().div_(255)
        x = (x - mean) / std
        with torch.autocast("cuda", dtype=torch.bfloat16):
            f = pooled_features(encoder, x)
        out.append(f.float().cpu())
    encoder.train(was_training)
    return torch.cat(out)


def cached(key: str, fn) -> torch.Tensor:
    f = Path(os.environ["HDDL_CACHE"]) / "features" / f"{key}.npy"
    if f.exists():
        return torch.from_numpy(np.load(f))
    f.parent.mkdir(parents=True, exist_ok=True)
    feat = fn()
    np.save(f, feat.numpy())
    return feat
