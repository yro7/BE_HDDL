"""GIF de l'évolution de l'espace latent pendant l'entraînement, un panneau par run.

Points : les 5000 images de requête du hold-out du train (toujours les mêmes), features de l'encodeur cible, colorées par classe.
Frames : l'encodeur non entraîné, puis un suivi toutes les 10 epochs. Chaque frame est une ACP en 2D, tournée (ou retournée) pour
coller à la frame précédente (Procrustes) : un signe d'axe arbitraire ne se voit pas comme un mouvement.
Usage : bash scripts/py.sh scripts/latent_gif.py sortie.gif run1 [run2 ...]
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.linalg import orthogonal_procrustes
from sklearn.decomposition import PCA

from ijepa_kit import data as D
from ijepa_kit.runs import run_dir

CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
out, names = sys.argv[1], sys.argv[2:]
labels = D.load_cifar10()["y_train"][D.holdout_split()[1]]


def frames_of(run):
    """Projections ACP alignées d'un run : [(epoch, points 2D)] et son journal de métriques."""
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


runs = {n: frames_of(n) for n in names}
images = []
for i in range(min(len(f) for f, _ in runs.values())):
    fig, ax = plt.subplots(1, len(runs), figsize=(4.6 * len(runs), 4.8), squeeze=False)
    for a, (n, (frames, log)) in zip(ax[0], runs.items()):
        epoch, xy = frames[i]
        a.scatter(*xy.T, c=labels, cmap="tab10", s=2, linewidths=0)
        a.set_xlim(-1.1, 1.1); a.set_ylim(-1.1, 1.1); a.set_xticks([]); a.set_yticks([])
        r = log.get(epoch)
        a.set_title(f"{n}, epoch {epoch}" + (f"\nkNN {r['knn_target']:.2f}, RankMe {r['rankme_target']:.0f}" if r else "\nnon entraîné"), fontsize=9)
    ax[0, 0].legend(handles=[plt.Line2D([], [], marker="o", linestyle="", color=plt.cm.tab10(k), label=c) for k, c in enumerate(CLASSES)],
                    fontsize=6, loc="lower left")
    fig.tight_layout(); fig.canvas.draw()
    images.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
    plt.close(fig)
images[0].save(out, save_all=True, append_images=images[1:], duration=[1200] + [700] * (len(images) - 2) + [2500], loop=0)
print(out, len(images), "images")
