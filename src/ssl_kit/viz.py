"""Interpretability figures, from the cached features.

- t-SNE: perplexity fixed across comparisons, fixed seed and subset; clean and corrupted in the same t-SNE, colored by condition
- latent_gif: the latent space during training (snapshots of the I-JEPA runs), PCA or t-SNE, one panel per run
- UMAP: planned, just not for now
- kNN grids: a corrupted query and its k clean neighbors (not written yet)
- Okabe-Ito palette everywhere (not written yet, no plotting code here for now)
"""

import numpy as np
import torch
from scipy.linalg import orthogonal_procrustes
from sklearn.decomposition import PCA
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


# Label order of data/imagenette (sorted synsets); 3 classes in color, the rest in gray, as in our t-SNE figures
CLASSES = ("tench", "English springer", "cassette player", "chain saw", "church", "French horn", "garbage truck",
           "gas pump", "golf ball", "parachute")
HIGHLIGHT = dict(zip((0, 4, 8), ("#257de0", "#f47230", "#00b894")))  # tench, church, golf ball


def latent_frames(run, method="pca", n=1000, perplexity=30, seed=0):
    """[(epoch, xy)] from the snapshots run.dir/latent/e<epoch>.pt (features of the clean test), on a fixed subset.

    Consecutive frames must not move for nothing: PCA frames are rotated onto the previous one (Procrustes, the sign
    of an axis is arbitrary), and each t-SNE starts from the previous layout.
    """
    files = sorted((run.dir / "latent").glob("e*.pt"), key=lambda f: int(f.stem[1:]))
    idx = data.subset("imagenette", "test", n, seed).numpy()
    frames, prev = [], None
    for f in files:
        x = torch.load(f).float().numpy()[idx]
        if method == "pca":
            xy = PCA(2, random_state=seed).fit_transform(x)
            if prev is not None:
                xy = xy @ orthogonal_procrustes(xy, prev)[0]
        else:
            with threadpool_limits(2):
                xy = TSNE(perplexity=perplexity, random_state=seed, metric="cosine",
                          init="pca" if prev is None else prev).fit_transform(x)
        xy = xy - xy.mean(0)
        xy = xy / np.abs(xy).max()
        frames.append((int(f.stem[1:]), xy))
        prev = xy
    return frames


def latent_gif(named_runs, out, method="pca", ms_per_frame=600):
    """GIF of the latent space during training, one panel per run: named_runs = {title: Run}."""
    import matplotlib.pyplot as plt
    from PIL import Image

    y = np.load(data.DATA / "imagenette" / "test_y.npy")[data.subset("imagenette", "test", 1000, 0).numpy()]
    frames = {t: latent_frames(r, method) for t, r in named_runs.items()}
    images = []
    for i in range(min(len(f) for f in frames.values())):
        fig, axes = plt.subplots(1, len(frames), figsize=(3.6 * len(frames), 3.9), squeeze=False,
                                 facecolor="white")  # the notebook backend makes it transparent, black in a GIF
        for a, (title, fr) in zip(axes[0], frames.items()):
            epoch, xy = fr[i]
            rest = ~np.isin(y, list(HIGHLIGHT))
            a.scatter(*xy[rest].T, s=4, color="#d0d0d0", lw=0)
            for cls, color in HIGHLIGHT.items():
                a.scatter(*xy[y == cls].T, s=6, color=color, lw=0, label=CLASSES[cls])
            a.set(xlim=(-1.1, 1.1), ylim=(-1.1, 1.1), xticks=[], yticks=[], title=f"{title}\nepoch {epoch}")
        axes[0, 0].legend(loc="lower left", fontsize=7, frameon=False)
        fig.suptitle(method.upper() if method == "pca" else "t-SNE", fontsize=10)
        fig.tight_layout()
        fig.canvas.draw()
        images.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
        plt.close(fig)
    images[0].save(out, save_all=True, append_images=images[1:], duration=ms_per_frame, loop=0)
    return out
