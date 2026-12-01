"""Interpretability figures, from the cached features.

- t-SNE: perplexity fixed across comparisons, fixed seed and subset; clean and corrupted in the same t-SNE, colored by condition
- UMAP: planned, just not for now
- kNN grids: a corrupted query and its k clean neighbors (not written yet)
- Okabe-Ito palette everywhere (not written yet, no plotting code here for now)
"""

import numpy as np
from sklearn.manifold import TSNE
from threadpoolctl import threadpool_limits

from . import data, runs
from .features import FeatureCache


def tsne(run, corruption=None, severity=None, n=1000, perplexity=30, seed=0, force=False):
    """One t-SNE of n test images: clean only, or clean and corrupted (2n points). Written to run.tsne_json.

    Cosine distance, like the kNN: on raw ResNet features the euclidean one also sees the change of norm.

    Rows of xy: the n clean images, then (given a corruption) the same n corrupted, in the order of idx.
    y and condition follow the rows of xy; idx (test indices) is per image.
    """
    if run.tsne_json.exists() and not force:
        return runs.read_json(run.tsne_json)
    cache = FeatureCache(run.ckpt)
    dataset = cache.cfg["dataset"]
    idx = data.subset(dataset, "test", n, seed)
    f = [cache(dataset, "test")] + ([cache(dataset, "test", corruption, severity)] if corruption else [])
    x = np.concatenate([g[idx.cuda()].cpu().numpy() for g in f])
    with threadpool_limits(2):  # on a shared machine, all 8 threads make it 2 to 4 times slower
        xy = TSNE(perplexity=perplexity, random_state=seed, init="pca", metric="cosine").fit_transform(x)
    y = np.load(data.DATA / dataset / "test_y.npy")[idx.numpy()]  # labels only, no need for data.load
    out = {"corruption": corruption, "severity": severity, "n": n, "perplexity": perplexity, "metric": "cosine",
           "seed": seed, "checkpoint": str(run.ckpt), "idx": idx.tolist(), "y": np.tile(y, len(f)).tolist(),
           "condition": ["clean"] * n + ["corrupted"] * (len(f) - 1) * n,
           "xy": np.round(xy.astype(np.float64), 3).tolist()}  # float64 first, else float32 noise in the JSON
    runs.write_json(run.tsne_json, out)
    return out
