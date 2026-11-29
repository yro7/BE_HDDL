"""Figures d'interprétabilité et courbes d'entraînement, à partir des JSONL de runs et des features en cache.

- courbes : loss, kNN (encodeur cible et contexte), RankMe, temps par epoch
- t-SNE : perplexité fixe entre comparaisons, seed et sous-ensemble fixes ; propre et corrompu dans un même t-SNE, colorés par condition (pas encore implémenté)
- UMAP : prévu, mais juste pas pr l'instant
- grilles des kNN : une requête corrompue et ses k voisins propres (pas encore implémenté)
- palette Okabe-Ito partout
"""
import json
from pathlib import Path

OKABE_ITO = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#000000"]


def read_jsonl(path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def plot_training(runs: dict[str, str], out: str) -> None:
    """runs : {étiquette: chemin du JSONL}. Une figure à 6 panneaux."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [("loss", "loss"), ("knn_target", "kNN encodeur cible"), ("knn_context", "kNN encodeur contexte"),
              ("rankme_target", "RankMe (cible)"), ("epoch_time_s", "temps par epoch (s)"), ("lr", "learning rate")]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, (key, title) in zip(axes.ravel(), panels):
        for i, (label, path) in enumerate(runs.items()):
            rows = [r for r in read_jsonl(path) if key in r]
            ax.plot([r["epoch"] for r in rows], [r[key] for r in rows], color=OKABE_ITO[i % len(OKABE_ITO)], label=label)
        ax.set_title(title)
        ax.set_xlabel("epoch")
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
