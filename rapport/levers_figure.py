"""Builds the executive summary's figure: one panel per lever, retention before and after it, from the eval.json files.

Run from the repository root: python rapport/levers_figure.py (writes rapport/levers.pdf).
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "experiments" / "train_and_evaluate_on_corruptions" / "results" / "runs"
NOJITTER = ROOT / "experiments" / "color_jitter_and_robustness" / "results" / "runs" / "lejepa_nojitter"
NOISES = ["gaussian_noise", "shot_noise", "impulse_noise"]
COL = {"MAE": "#257de0", "I-JEPA": "#d62728", "LeJEPA": "#2ca02c"}  # the deck's colours
INK, GREY = "#191919", "#666666"
SEV = range(1, 6)
CHANCE = 0.1  # 10 classes: retention counted above chance, as ssl_kit.metrics.robustness.retention


def retention(run_dir, run, corruptions):
    """Retention above chance (%) at severities 1 to 5 and clean accuracy (%), as in the text: per seed, then the mean of the two."""
    evs = [json.loads((run_dir / f"{run}_s{s}.eval.json").read_text()) for s in (0, 1)]
    ret = [100 * sum((e["corrupted"][c][str(k)]["linear"] - CHANCE) / (e["clean"]["linear"] - CHANCE)
                     for e in evs for c in corruptions) / (2 * len(corruptions)) for k in SEV]
    return ret, 100 * sum(e["clean"]["linear"] for e in evs) / 2


plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                     "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "font.size": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#b5b5b5",
                     "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e4e4e4", "grid.linewidth": 0.6,
                     "xtick.color": "#444444", "ytick.color": "#444444", "text.color": INK,
                     "axes.labelcolor": INK, "legend.frameon": False, "lines.linewidth": 1.6})
fig, axes = plt.subplots(1, 3, figsize=(6.7, 2.05), sharey=True)


def before_after(ax, before, after, labels):
    """Dashed curve without the lever, solid curve with it; the clean accuracy goes in brackets in the legend."""
    for (ret, clean), ls, label in zip((before, after), ("--", "-"), labels):
        ax.plot(SEV, ret, ls=ls, color=COL["LeJEPA"], label=f"{label} ({clean:.0f} %)")
        ax.annotate(f"{ret[-1]:.0f}", (5, ret[-1]), xytext=(4, 0), textcoords="offset points", va="center",
                    fontsize=7.5, color=INK)


# 1. Train on the corruption: LeJEPA, trained on clean or on fully noised images, tested on Gaussian noise.
ax = axes[0]
before_after(ax, retention(RUNS / "lejepa", "p0", ["gaussian_noise"]),
             retention(RUNS / "lejepa", "gaussian_noise_sev5_p1", ["gaussian_noise"]), ("clean train", "noisy train"))
ax.legend(loc="lower left", fontsize=7, handlelength=2.2, borderaxespad=0.2)
ax.set_title("1. Train on the corruption\nLeJEPA, Gaussian noise", fontsize=8.5, loc="left")

# 2. Latent target: each minimal pair, pixel target (dashed) against latent target (solid), mean of the three noises.
ax = axes[1]
for recipe, pixel, latent in (("MAE", "mae", "mae_latent"), ("I-JEPA", "ijepa_pixels", "ijepa")):
    ax.plot(SEV, retention(RUNS / pixel, "p0", NOISES)[0], ls="--", color=COL[recipe])
    ax.plot(SEV, retention(RUNS / latent, "p0", NOISES)[0], color=COL[recipe])
ax.annotate("I-JEPA recipe", (2.6, 87), fontsize=7.5, color=INK)
ax.annotate("MAE recipe", (1.05, 44), fontsize=7.5, color=INK)
ax.plot([], [], ls="--", color=GREY, label="pixel target")
ax.plot([], [], color=GREY, label="latent target")
ax.legend(loc="lower left", fontsize=7, handlelength=2.2, borderaxespad=0.2)
ax.set_title("2. Predict embeddings, not pixels\nboth recipes, noise (mean of 3)", fontsize=8.5, loc="left")

# 3. Colour augmentation: LeJEPA with and without ColorJitter, tested on contrast.
ax = axes[2]
before_after(ax, retention(NOJITTER, "p0", ["contrast"]), retention(RUNS / "lejepa", "p0", ["contrast"]),
             ("no colour jitter", "colour jitter"))
ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.66), fontsize=7, handlelength=2.2, borderaxespad=0.2)
ax.set_title("3. Augment what should be ignored\nLeJEPA, contrast", fontsize=8.5, loc="left")

for ax in axes:
    ax.set_xticks(list(SEV))
    ax.set_xlim(0.8, 5.6)
    ax.set_ylim(0, 100)
    ax.set_xlabel("severity", labelpad=1)
axes[0].set_ylabel("retention (%)")
fig.tight_layout(pad=0.3, w_pad=1.2)
fig.savefig(Path(__file__).resolve().parent / "levers.pdf")
