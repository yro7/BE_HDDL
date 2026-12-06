"""Feature extraction from a frozen backbone, with an on-disk cache.

Cache key: checkpoint, dataset, split, corruption, severity, seed.
Extracted once, then kNN, probe, CKA and t-SNE read from the cache.

Layout: <ckpt folder>/features/<ckpt stem>/<dataset>_<split>[_<corruption>_<severity>_seed<TEST_SEED>].pt
Each file keeps the features in the dtype the net produced (bf16 for a ResNet under autocast, so no loss)
and the mtime/size of the checkpoint they come from: if the checkpoint changes, they are recomputed.
Features copied from another machine may bring <dataset>_<split>_y.npy, the labels in their row order (labels()).
"""

import os
from pathlib import Path

import numpy as np
import torch

from . import augment, corrupt, data, models

BS = 1024


class FeatureCache:
    """cache(dataset, split, corruption=None, severity=None) -> feat (N, F) float32 on cuda.

    net: an already loaded model, else the checkpoint is loaded on the first cache miss.
    """

    def __init__(self, ckpt, net=None):
        self.ckpt = Path(ckpt)
        self.dir = self.ckpt.parent / "features" / self.ckpt.stem
        self._net, self._cfg = net, None
        self._data = {}  # dataset -> data.load(dataset), only on a miss

    @property
    def cfg(self):
        if self._cfg is None:  # mmap: reads the config without the weights
            self._cfg = torch.load(self.ckpt, map_location="cpu", mmap=True, weights_only=False)["config"]
        return self._cfg

    @property
    def net(self):
        if self._net is None:
            self._net, self._cfg = models.load(self.ckpt)
        return self._net

    def path(self, dataset, split, corruption=None, severity=None):
        name = f"{dataset}_{split}"
        if corruption is not None:
            name += f"_{corruption}_{severity}_seed{corrupt.TEST_SEED}"
        return self.dir / f"{name}.pt"

    def stamp(self):
        st = os.stat(self.ckpt)
        return [st.st_mtime_ns, st.st_size]

    def cached(self, dataset, split, corruption=None, severity=None, device="cuda"):
        """The cached features, or None: never extracts. Without the checkpoint on this machine (features copied from
        the machine that trained it), the file is trusted as it is."""
        path = self.path(dataset, split, corruption, severity)
        if not path.exists():
            return None
        d = torch.load(path, map_location=device, weights_only=True)
        if self.ckpt.exists() and d["ckpt"] != self.stamp():
            return None
        return d["feat"].float()

    def labels(self, dataset, split):
        """The labels in the row order of these features. Features copied from a machine whose split has another row
        order come with that machine's labels, <dataset>_<split>_y.npy next to them; otherwise the local split's."""
        path = self.dir / f"{dataset}_{split}_y.npy"
        if not path.exists():
            path = data.DATA / dataset / f"{split}_y.npy"
        return torch.from_numpy(np.load(path, allow_pickle=False)).long()

    def __call__(self, dataset, split, corruption=None, severity=None):
        if corruption is not None and split != "test":
            raise ValueError(f"corrupted sets only exist for the test split, not {split}")
        if self.ckpt.exists() and (feat := self.cached(dataset, split, corruption, severity)) is not None:
            return feat
        path, stamp = self.path(dataset, split, corruption, severity), self.stamp()
        feat = self.extract(self.images(dataset, split, corruption, severity))
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        torch.save({"feat": feat.cpu(), "ckpt": stamp}, tmp)
        os.replace(tmp, path)  # a crash mid-write leaves no half file
        return feat.float()

    def images(self, dataset, split, corruption=None, severity=None):
        if corruption is not None:
            return corrupt.test_set(dataset, corruption, severity)  # CPU uint8
        if dataset not in self._data:
            self._data[dataset] = data.load(dataset)
        return self._data[dataset][f"{split}_x"]

    @torch.no_grad()
    def extract(self, x):
        """x uint8 (N, 3, H, W), on CPU or cuda -> feat (N, F) on cuda, in the net's output dtype."""
        net, res = self.net, self.cfg["res"]
        was_training = net.training
        net.eval()
        out = []
        for i in range(0, len(x), BS):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                # contiguous: an NHWC view picks other conv kernels, and bf16 then gives slightly different features
                out.append(net.features(augment.to_eval(x[i:i + BS].cuda().contiguous(), res))[0])
        net.train(was_training)
        return torch.cat(out)
