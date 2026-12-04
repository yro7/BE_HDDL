"""Agrège les résultats du pilote : tableau markdown + figure des courbes d'apprentissage.

Usage : bash scripts/py.sh experiments/exp_0_pilote/summarize.py [préfixe des runs à exclure ...]
Sorties : results/exp_0_pilote/resume.md, results/exp_0_pilote/courbes.png
"""

import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "results", "exp_0_pilote")
DATASETS = ["cifar10", "tinyimagenet", "imagenette"]
# couleur fixe par backbone (Okabe-Ito), quel que soit le panneau
COLORS = {"resnet18": "#0072B2", "vit_tiny": "#E69F00", "vit_small": "#009E73", "vit_base": "#CC79A7",
          "resnet50": "#56B4E9"}


def label(c):
    return c["arch"] + (f"/{c['patch']}" if c.get("patch") else "")


def load_runs(exclude):
    runs = []
    for f in sorted(glob.glob(os.path.join(RES, "*.json"))):
        name = os.path.basename(f)[:-5]
        if name.startswith("bench") or any(name.startswith(e) for e in exclude):
            continue
        r = json.load(open(f))
        log = os.path.join(RES, name + ".log.jsonl")
        r["curve"] = [json.loads(l) for l in open(log)] if os.path.exists(log) else []
        r["name"] = name
        runs.append(r)
    return runs


def table(runs):
    rows = ["| run | params backbone | epochs | train (min) | kNN k=20 | kNN k=200 | linear | online | RankMe | loss test |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(runs, key=lambda r: (r["config"]["dataset"], r["config"]["params_backbone"])):
        c, m = r["config"], r["metrics"]
        rows.append(f"| {r['name']} | {c['params_backbone'] / 1e6:.1f} M | {r['epochs_done']} | {r['train_min']:.0f} "
                    f"| {m['knn20_feat']:.3f} | {m['knn200_feat']:.3f} | {m['linear_feat']:.3f} | {m['online_acc']:.3f} "
                    f"| {m['rankme_feat']:.0f} / {m['dim_feat']} | {m['test_lejepa']:.3f} |")
    return "\n".join(rows)


def figure(runs, path):
    present = [d for d in DATASETS if any(r["config"]["dataset"] == d for r in runs)]
    fig, axes = plt.subplots(1, len(present), figsize=(4.2 * len(present), 3.4), squeeze=False)
    for ax, d in zip(axes[0], present):
        for r in [r for r in runs if r["config"]["dataset"] == d]:
            pts = [(p["time_min"], p["online_acc"]) for p in r["curve"] if "online_acc" in p]
            if not pts:
                continue
            x, y = zip(*pts)
            col = COLORS.get(r["config"]["arch"], "#555555")
            ls = "--" if r["config"].get("patch") in (4, 8) and d == "imagenette" else "-"
            ax.plot(x, y, color=col, lw=2, ls=ls)
            ax.plot(x[-1], y[-1], "o", color=col, ms=5, mec="white", mew=1.5)
            ax.annotate(f"{label(r['config'])} {y[-1]:.0%}", (x[-1], y[-1]), xytext=(4, 0),
                        textcoords="offset points", fontsize=8, va="center", color="#333333")
        ax.set_title(d, fontsize=10, loc="left")
        ax.set_xlabel("temps d'entraînement (min)", fontsize=8)
        ax.grid(True, color="#e5e5e5", lw=0.6)
        ax.tick_params(labelsize=8, colors="#555555")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.margins(x=0.25)
    axes[0][0].set_ylabel("accuracy sonde en ligne (test)", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    runs = load_runs(sys.argv[1:])
    md = table(runs)
    bench = [json.loads(l) for l in open(os.path.join(RES, "bench.jsonl"))] if os.path.exists(
        os.path.join(RES, "bench.jsonl")) else []
    md += "\n\n| dataset | backbone | params | grad ckpt | s / pas | min / epoch | mémoire (Go) |\n|---|---|---|---|---|---|---|\n"
    for b in bench:
        md += (f"| {b['dataset']} | {b['arch']}{'/' + str(b['patch']) if b['patch'] else ''} | {b['params_backbone_M']} M "
               f"| {'oui' if b.get('grad_ckpt') else 'non'} | {b['step_s']} | {b['epoch_min']} | {b['peak_mem_GB']} |\n")
    open(os.path.join(RES, "resume.md"), "w").write(md)
    if runs:
        figure(runs, os.path.join(RES, "courbes.png"))
    print(md)
