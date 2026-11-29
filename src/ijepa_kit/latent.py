"""Projection ACP 2D de l'espace latent au cours de l'entraînement (partagée par le GIF et le rapport).

Points : les 5000 images de requête du hold-out du train (toujours les mêmes), features de l'encodeur cible.
Chaque frame est une ACP en 2D, tournée (ou retournée) pour coller à la frame précédente (Procrustes) :
un signe d'axe arbitraire ne se voit pas comme un mouvement.
"""
import json

import numpy as np
from scipy.linalg import orthogonal_procrustes
from sklearn.decomposition import PCA

from ijepa_kit import data as D
from ijepa_kit.runs import run_dir

CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


def query_labels():
    return D.load_cifar10()["y_train"][D.holdout_split()[1]]


def frames_of(run):
    """Projections ACP alignées d'un run : [(epoch, points 2D)] et son journal de métriques {epoch: ligne}."""
    files = sorted((run_dir(run) / "latent").glob("ep*.npy"), key=lambda f: int(f.stem[2:]))
    frames, previous = [], None
    for f in files:
        xy = PCA(n_components=2).fit_transform(np.load(f).astype(np.float32))
        xy = (xy - xy.mean(0)) / np.abs(xy - xy.mean(0)).max()
        if previous is not None:
            xy = xy @ orthogonal_procrustes(xy, previous)[0]
        frames.append((int(f.stem[2:]), xy))
        previous = xy
    log = {r["epoch"]: r for r in map(json.loads, (run_dir(run) / "metrics.jsonl").read_text().splitlines()) if "knn_target" in r}
    return frames, log
