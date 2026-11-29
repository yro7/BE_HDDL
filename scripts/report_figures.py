"""Figures du rapport d'état des lieux, depuis les metrics.jsonl et eval_target.json.
Usage : bash scripts/py.sh scripts/report_figures.py [--out DIR]
"""
import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ijepa_kit import data as D
from ijepa_kit.latent import CLASSES, frames_of, query_labels
from ijepa_kit.metrics.robustness import BENCHMARK, VALIDATION
from ijepa_kit.vendor.multiblock import MaskCollator

CLEAN, NOISY = "#1f4e9c", "#e07b00"
BASE = ["baseline_clean_s0", "baseline_clean_s1", "baseline_clean_s2"]
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False})


def rows(path):
    return [json.loads(l) for l in open(path) if l.startswith("{")]


def col(r, k):
    p = [(x["epoch"], x[k]) for x in r if k in x]
    return np.array([a for a, _ in p]), np.array([b for _, b in p])


E100 = {"e100_clean_s0": ("propre", CLEAN), "e100_gaussian_noise_s5_s0": ("gaussien", NOISY),
        "e100_defocus_blur_s5_s0": ("defocus", "#2a9d8f"), "e100_fog_s5_s0": ("fog", "#7b6fb0")}


def figures_e100(res, out):
    """Tour de 4 runs de 100 epochs : jeux d'entraînement, courbes, CE par corruption, ACP de l'espace latent."""
    # jeux d'entraînement : les 8 premières images du train, propre puis chaque corruption (sévérité 5)
    fig, ax = plt.subplots(4, 8, figsize=(8, 4.3))
    for i, (name, lab) in enumerate([("cifar10", "propre"), ("cifar10_gaussian_noise_s5_seed0", "gaussien"),
                                     ("cifar10_defocus_blur_s5_seed0", "defocus"), ("cifar10_fog_s5_seed0", "fog")]):
        x = D.load_cifar10(name)["x_train"][:8]
        for j in range(8):
            ax[i, j].imshow(x[j]); ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
        ax[i, 0].set_ylabel(lab, fontsize=8)
    fig.tight_layout(); fig.savefig(out / "e100_train_sets.pdf"); plt.close(fig)

    # courbes
    M = {n: rows(res / n / "metrics.jsonl") for n in E100}
    fig, ax = plt.subplots(1, 3, figsize=(10, 2.9))
    for n, r in M.items():
        for a, k, t in zip(ax, ["loss", "knn_target", "rankme_target"], ["perte I-JEPA", "kNN hold-out", "RankMe"]):
            e, v = col(r, k)
            a.plot(e, v, color=E100[n][1], lw=1.2, label=E100[n][0]); a.set_title(t); a.set_xlabel("epoch")
    ax[1].axhline(0.3006, color="gray", ls="--", lw=0.8)
    ax[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "e100_curves.pdf"); plt.close(fig)

    # CE par corruption des trois modèles entraînés sur du bruit
    G = json.load(open(res / "robustness_e100.json"))["groups"]
    names = BENCHMARK + VALIDATION
    fig, ax = plt.subplots(figsize=(9.5, 3.4))
    for k, g in enumerate(["gaussian", "defocus", "fog"]):
        pc = G[g][0]["per_corruption"]
        ax.bar(np.arange(len(names)) + (k - 1) * 0.27, [100 * pc[c]["ce"] for c in names], 0.27, color=list(E100.values())[k + 1][1], label=g)
    ax.axhline(100, color=CLEAN, lw=1)
    ax.set_xticks(range(len(names))); ax.set_xticklabels([c.replace("_", " ") for c in names], rotation=60, ha="right", fontsize=7)
    ax.set_ylim(80, 115); ax.set_ylabel("CE (%), propre = 100"); ax.legend(fontsize=7, ncol=3)
    fig.tight_layout(); fig.savefig(out / "e100_ce.pdf"); plt.close(fig)

    # ACP de l'espace latent : une ligne par run, quelques epochs
    labels, shown = query_labels(), [0, 10, 30, 100]
    fig, ax = plt.subplots(4, 4, figsize=(8.6, 8.6))
    for i, n in enumerate(E100):
        frames, log = frames_of(n)
        for j, (ep, xy) in enumerate(f for f in frames if f[0] in shown):
            ax[i, j].scatter(*xy.T, c=labels, cmap="tab10", s=1.2, linewidths=0)
            ax[i, j].set_xlim(-1.1, 1.1); ax[i, j].set_ylim(-1.1, 1.1); ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
            ax[i, j].set_title(f"{E100[n][0]}, epoch {ep}" + (f" (kNN {log[ep]['knn_target']:.2f})" if ep in log else " (non entraîné)"), fontsize=7.5)
    ax[0, 0].legend(handles=[plt.Line2D([], [], marker="o", ls="", color=plt.cm.tab10(k), label=c) for k, c in enumerate(CLASSES)], fontsize=5, loc="lower left")
    fig.tight_layout(); fig.savefig(out / "e100_latent_pca.pdf"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = Path(os.environ["HDDL_RESULTS"])
    out = Path(a.out) if a.out else res / "figures"
    out.mkdir(parents=True, exist_ok=True)
    M = {n: rows(res / n / "metrics.jsonl") for n in BASE + ["noisy_gaussian_s5_s0"]}
    E = {n: json.load(open(res / n / "eval_target.json")) for n in M}

    # 1. courbes d'entrainement
    fig, ax = plt.subplots(2, 3, figsize=(10, 5.4))
    for n, r in M.items():
        c, lab = (NOISY, "bruité s0") if "noisy" in n else (["#1f4e9c", "#6fa0e0", "#0a2a5e"][int(n[-1])], "propre " + n[-2:])
        for k, (i, j, t) in {"loss": (0, 0, "perte I-JEPA"), "knn_target": (0, 1, "kNN hold-out (encodeur cible)"),
                             "rankme_target": (0, 2, "RankMe"), "epoch_time_s": (1, 0, "temps par epoch (s)"),
                             "ema": (1, 1, "momentum EMA"), "lr": (1, 2, "learning rate")}.items():
            e, v = col(r, k)
            ax[i, j].plot(e, v, color=c, lw=1.0, alpha=0.9, label=lab if (i, j) == (0, 0) else None)
            ax[i, j].set_title(t)
    ax[0, 1].axhline(0.3006, color="gray", ls="--", lw=0.8); ax[0, 1].text(150, 0.31, "plancher non entraîné 0.30", fontsize=7, color="gray")
    ax[1, 0].set_ylim(30, 40)
    for x in ax[1]:
        x.set_xlabel("epoch")
    ax[0, 0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "training_curves.pdf"); plt.close(fig)

    # 2. criblage du learning rate
    S = {"lr 1e-3 (officiel, non mis à l'échelle)": res / "screening" / "baseline_lr1e-3_s0.jsonl",
         "lr 5e-4": res / "screening" / "screen_lr5e-4_s0.jsonl",
         "lr 2.5e-4 prédicteur 12 couches": res / "screening" / "screen_lr2.5e-4_pred12_s0.jsonl",
         "lr 2.5e-4 (retenu)": res / "baseline_clean_s0" / "metrics.jsonl"}
    fig, ax = plt.subplots(1, 2, figsize=(8.5, 3.2))
    for (lab, p), c in zip(S.items(), ["#b2182b", "#ef8a62", "#999999", CLEAN]):
        r = rows(p)
        for j, k in enumerate(["knn_target", "rankme_target"]):
            e, v = col(r, k)
            ax[j].plot(e[e <= 100], v[e <= 100], marker="o", ms=3, color=c, label=lab)
    ax[0].axhline(0.3006, color="gray", ls="--", lw=0.8)
    ax[0].set_title("kNN hold-out"); ax[1].set_title("RankMe")
    for x in ax: x.set_xlabel("epoch")
    ax[0].legend(fontsize=6.5)
    fig.tight_layout(); fig.savefig(out / "lr_screening.pdf"); plt.close(fig)

    # 3. exemples de bruit
    d = D.load_cifar10(); cdir = Path(os.environ["HDDL_SCRATCH"]) / "data" / "cifar10c"
    gn = np.load(cdir / "gaussian_noise.npy")
    idx = [3, 7, 11, 20, 30, 41]
    sig = ["propre", "0.04", "0.06", "0.08", "0.09", "0.10"]
    fig, ax = plt.subplots(len(idx), 6, figsize=(6.4, 6.4))
    for i, k in enumerate(idx):
        for j in range(6):
            im = d["x_test"][k] if j == 0 else gn[(j - 1) * 10000 + k]
            ax[i, j].imshow(im); ax[i, j].axis("off")
            if i == 0: ax[i, j].set_title(("σ=" if j else "") + sig[j], fontsize=8)
    fig.tight_layout(); fig.savefig(out / "noise_examples.pdf"); plt.close(fig)

    # 4. masques d'I-JEPA (tirés avec le vrai collateur, config baseline)
    cfg = {"patch": 2, "crop": 32}
    col_ = MaskCollator(input_size=32, patch_size=2, pred_mask_scale=(0.15, 0.2), enc_mask_scale=(0.85, 1.0), aspect_ratio=(0.75, 1.5),
                        nenc=1, npred=4, allow_overlap=False, min_keep=10)
    fig, ax = plt.subplots(1, 4, figsize=(8.5, 2.4))
    colors = ["#d73027", "#4575b4", "#1a9850", "#984ea3"]
    for j in range(4):
        img = torch.from_numpy(d["x_test"][j * 5 + 1]).permute(2, 0, 1).float() / 255
        (_, me, mp) = col_([(img, 0)] * 2)
        ov = np.zeros((16, 16, 4))
        ctx = np.zeros(256, bool); ctx[me[0][0].numpy()] = True
        ov[ctx.reshape(16, 16)] = [0.2, 0.2, 0.2, 0.0]
        ov[~ctx.reshape(16, 16)] = [1, 1, 1, 0.75]
        ax[j].imshow(d["x_test"][j * 5 + 1], extent=(0, 16, 16, 0)); ax[j].imshow(ov, extent=(0, 16, 16, 0))
        for b, c in enumerate(colors):
            m = np.zeros(256, bool); m[mp[b][0].numpy()] = True
            mm = np.zeros((16, 16, 4)); mm[m.reshape(16, 16)] = matplotlib.colors.to_rgba(c, 0.55)
            ax[j].imshow(mm, extent=(0, 16, 16, 0))
        ax[j].set_title(f"contexte {int(ctx.sum())} tokens", fontsize=8); ax[j].axis("off")
    fig.tight_layout(); fig.savefig(out / "masks.pdf"); plt.close(fig)

    # 5. robustesse : accuracy selon la sévérité (bruit gaussien) et CE par corruption
    def acc(n, c): return np.array([r["linear"] for r in E[n]["cifar10c"][c]])
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.1))
    for ci, c in enumerate(["gaussian_noise", "shot_noise", "fog"]):
        b = np.array([acc(n, c) for n in BASE]); nz = acc("noisy_gaussian_s5_s0", c)
        s = np.arange(1, 6)
        ax[ci].errorbar(s, b.mean(0), b.std(0), color=CLEAN, marker="o", ms=3, label="propre (3 seeds)")
        ax[ci].plot(s, nz, color=NOISY, marker="o", ms=3, label="bruité s0")
        ax[ci].set_title(c.replace("_", " ")); ax[ci].set_xlabel("sévérité"); ax[ci].set_ylim(0.05, 0.8)
    ax[0].set_ylabel("accuracy (sonde linéaire)"); ax[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "robustness_severity.pdf"); plt.close(fig)

    R = json.load(open(res / "robustness.json"))["groups"]["noisy_gaussian_s5"][0]["per_corruption"]
    names = BENCHMARK + VALIDATION
    fig, ax = plt.subplots(figsize=(9, 3.4))
    v = [100 * R[c]["ce"] for c in names]
    ax.bar(range(len(names)), v, color=[NOISY if c.endswith("noise") else "#aaaaaa" for c in names])
    ax.axhline(100, color=CLEAN, lw=1)
    ax.set_xticks(range(len(names))); ax.set_xticklabels([c.replace("_", " ") for c in names], rotation=60, ha="right", fontsize=7)
    ax.set_ylabel("CE du modèle bruité (%)"); ax.text(len(names) - 0.5, 102, "référence propre = 100", ha="right", fontsize=7, color=CLEAN)
    fig.tight_layout(); fig.savefig(out / "ce_per_corruption.pdf"); plt.close(fig)

    figures_e100(res, out)
    print("figures:", sorted(p.name for p in out.glob("*.pdf")))


if __name__ == "__main__":
    main()
