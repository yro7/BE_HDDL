"""Loading of the .npy datasets ($HDDL_SCRATCH/data/<dataset>/) and fixed-seed subsets.

The drawn indices are saved: the t-SNE and the figures always use the same images.
"""

import os
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("HDDL_SCRATCH", ROOT / ".scratch")) / "data"


def load(dataset, device="cuda"):
    """Whole dataset on the device: train_x / test_x uint8 (N, 3, H, W), train_y / test_y int64, num_classes."""
    d = {}
    for split in ("train", "test"):
        x = np.load(DATA / dataset / f"{split}_x.npy")
        d[f"{split}_x"] = torch.from_numpy(x).to(device).permute(0, 3, 1, 2).contiguous()
        d[f"{split}_y"] = torch.from_numpy(np.load(DATA / dataset / f"{split}_y.npy")).long().to(device)
    d["num_classes"] = int(d["train_y"].max()) + 1
    return d


def subset(dataset, split, n, seed=0):
    """n indices drawn without replacement, sorted, as a CPU LongTensor. Saved on first call, read back after."""
    path = DATA / dataset / "subsets" / f"{split}_n{n}_s{seed}.npy"
    if not path.exists():
        size = len(np.load(DATA / dataset / f"{split}_y.npy"))
        idx = np.sort(np.random.default_rng(seed).choice(size, n, replace=False))
        path.parent.mkdir(exist_ok=True)
        np.save(path, idx)
    return torch.from_numpy(np.load(path)).long()
