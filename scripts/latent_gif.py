"""GIF de l'évolution de l'espace latent pendant l'entraînement, un panneau par run.

Frames : l'encodeur non entraîné, puis un suivi toutes les 10 epochs (ACP : voir ijepa_kit/latent.py).
Usage : bash scripts/py.sh scripts/latent_gif.py sortie.gif run1 [run2 ...]
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from ijepa_kit.latent import CLASSES, frames_of, query_labels

out, names = sys.argv[1], sys.argv[2:]
labels = query_labels()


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
