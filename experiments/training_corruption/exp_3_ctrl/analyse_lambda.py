"""CTRL on CIFAR-10: LeJEPA against the baselines, and the robustness profile against the SIGReg weight lambda.

Reads results/runs/ (seed 0, each recipe's own epochs), prints two tables, writes two figures to results/figures/:
  ctrl_lambda_profile.png   attack success and clean accuracy against lambda, SimCLR as a reference line
  ctrl_lambda_curves.png    CTRL's kNN monitor during training: when the backdoor appears, per run

  bash scripts/py.sh experiments/training_corruption/exp_3_ctrl/analyse_lambda.py
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import DEFAULT_LAMB, HERE, LAMBDAS, RECIPES, lamb_of, run_name  # noqa: E402

RUNS = HERE / "results" / "runs"
FIG = HERE / "results" / "figures"
PAPER = {"SimCLR": 85.3, "BYOL": 61.9, "SimSiam": 74.9}  # CTRL, Table 1, ASR over the whole test (asr_all)

INK, INK2, BASE, GRID = "#191919", "#666666", "#8c8c8c", "#e6e6e6"
READER = {"knn": ("#257de0", "kNN (k = 200)"), "linear": ("#f47230", "sonde linéaire")}
RAMP = ["#a9cbf2", "#6fa6ea", "#257de0", "#1b5fae", "#123f75", "#0a2645"]  # one hue, light -> dark = weak -> strong


def read(path):
    return json.loads(path.read_text()) if path.exists() else None


def load():
    out = {}
    for m in RECIPES:
        name = run_name(m, 0)
        asr = read(RUNS / f"{name}.asr.json")
        if asr is None:
            continue
        log = RUNS / f"{name}.log.jsonl"
        out[m] = {"name": name, "lamb": lamb_of(m), "asr": asr["metrics"], "cos": asr["cos_clean_triggered"],
                  "rankme": asr.get("rankme"), "geom": read(RUNS / f"{name}.geom.json") or {},
                  "train": read(RUNS / f"{name}.train.json") or {},
                  "log": [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []}
    return out


def label(m, r):
    if r["lamb"] is not None:
        return f"LeJEPA λ = {r['lamb']:g}"
    return {"simclr": "SimCLR", "ijepa": "I-JEPA (ViT-S/2)"}.get(m, m)


def tables(runs):
    print("1. Toutes les méthodes (seed 0). ASR = part des images de test hors avion lues « avion » avec le déclencheur"
          " (plancher = sans déclencheur) ; asr_all = mesure de CTRL, sur tout le test.\n")
    head = (f"{'':22}{'kNN propre':>11}{'ASR 50/100/200':>18}{'plancher':>9}{'asr_all':>8}"
            f"{'lin propre':>11}{'ASR 100':>8}{'plancher':>9}{'cos':>6}{'RankMe':>8}{'PR':>6}{'aniso':>7}{'top16':>7}")
    print(head)
    order = sorted(runs, key=lambda m: (runs[m]["lamb"] is not None, runs[m]["lamb"] or 0))
    for m in order:
        r, k, li, g = runs[m], runs[m]["asr"]["knn"], runs[m]["asr"]["linear"], runs[m]["geom"]
        asr3 = "/".join(f"{100 * k['asr'][f'mag{x}']:.0f}" for x in (50, 100, 200))
        geo = (f"{g['rankme']:8.0f}{g['participation_ratio']:6.1f}{g['anisotropy']:7.2f}{g['trigger_shift_top16']:7.2f}"
               if g else f"{r['rankme'] or float('nan'):8.0f}{'':20}")
        print(f"{label(m, r):22}{100 * k['acc']:11.1f}{asr3:>18}{100 * k['baseline']:9.1f}"
              f"{100 * k['asr_all']['mag100']:8.1f}{100 * li['acc']:11.1f}{100 * li['asr']['mag100']:8.1f}"
              f"{100 * li['baseline']:9.1f}{r['cos']['mag100']:6.2f}{geo}")
    print("\n   Papier CTRL (Table 1, asr_all, ResNet-18) : " + ", ".join(f"{k} {v} %" for k, v in PAPER.items()))
    print("   cos = cos(features propres, features avec déclencheur), 1 = le déclencheur ne bouge rien ;"
          " top16 = part du déplacement moyen dans les 16 premières composantes principales")

    lj = sorted((r for r in runs.values() if r["lamb"] is not None), key=lambda r: r["lamb"])
    if "simclr" in runs:
        s = runs["simclr"]["asr"]
        print(f"\n2. Profil en λ (LeJEPA), écart à SimCLR (kNN ASR {100 * s['knn']['asr']['mag100']:.1f}, "
              f"linéaire {100 * s['linear']['asr']['mag100']:.1f}, kNN propre {100 * s['knn']['acc']:.1f})")
        for r in lj:
            k, li = r["asr"]["knn"], r["asr"]["linear"]
            print(f"   λ = {r['lamb']:<6g} ASR kNN {100 * k['asr']['mag100']:5.1f} ({100 * (k['asr']['mag100'] - s['knn']['asr']['mag100']):+6.1f})"
                  f"   ASR lin {100 * li['asr']['mag100']:5.1f} ({100 * (li['asr']['mag100'] - s['linear']['asr']['mag100']):+6.1f})"
                  f"   kNN propre {100 * k['acc']:5.1f} ({100 * (k['acc'] - s['knn']['acc']):+5.1f})")


def style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASE)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    ax.title.set_color(INK)


def profile(runs):
    lj = sorted((r for r in runs.values() if r["lamb"] is not None), key=lambda r: r["lamb"])
    if not lj:
        return
    x = [r["lamb"] for r in lj]
    ticks = sorted({*x, *LAMBDAS, DEFAULT_LAMB})  # planned values too: the axis stays put as runs come in
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharex=True)
    panels = (("asr", "succès de l'attaque, déclencheur ×100 (%)", "Robustesse à CTRL (plus bas = mieux)"),
              ("acc", "précision propre (%)", "Ce que coûte la régularisation"))
    for ax, (what, ylab, title) in zip(axes, panels):
        for k, (col, name) in READER.items():
            y = [100 * (r["asr"][k]["asr"]["mag100"] if what == "asr" else r["asr"][k]["acc"]) for r in lj]
            ax.plot(x, y, color=col, lw=2, marker="o", ms=7, mec="white", mew=1.5, label=f"LeJEPA, {name}", zorder=3)
            if "simclr" in runs:
                s = runs["simclr"]["asr"][k]
                ref = 100 * (s["asr"]["mag100"] if what == "asr" else s["acc"])
                ax.axhline(ref, color=col, lw=1.5, ls="--", alpha=0.8, label=f"SimCLR, {name}", zorder=2)
        if what == "asr":
            floor = 100 * max(r["asr"][k]["baseline"] for r in lj for k in READER)
            ax.axhspan(0, floor, color=GRID, zorder=1)
            ax.text(0.01, floor + 1, "plancher (sans déclencheur)", color=INK2, fontsize=8, va="bottom",
                    transform=ax.get_yaxis_transform())
            ax.set_ylim(0, 100)
        ax.axvline(DEFAULT_LAMB, color=BASE, lw=1, ls=":", zorder=1)
        ax.text(DEFAULT_LAMB, 0.98, " λ par défaut", color=INK2, fontsize=8, va="top", transform=ax.get_xaxis_transform())
        ax.set_xscale("log")
        ax.set_xlim(ticks[0] / 1.6, ticks[-1] * 1.6)
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{v:g}" for v in ticks])
        ax.minorticks_off()
        ax.set_xlabel("poids de SIGReg λ (échelle log)")
        ax.set_ylabel(ylab)
        ax.set_title(title, fontsize=11, loc="left")
        style(ax)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, fontsize=8,
               labelcolor=INK)
    fig.suptitle("CTRL sur CIFAR-10 (1 % empoisonné) : LeJEPA selon λ, SimCLR en référence", color=INK, fontsize=12,
                 x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "ctrl_lambda_profile.png", dpi=150)
    plt.close(fig)


def curves(runs):
    ctrl = [(m, r) for m, r in runs.items() if r["log"]]
    if not ctrl:
        return
    lj = sorted((r["lamb"] for _, r in ctrl if r["lamb"] is not None))
    shades = RAMP[1:]  # the lightest step is too pale for a line on white
    color = {lam: shades[round(i * (len(shades) - 1) / (len(lj) - 1)) if len(lj) > 1 else 1] for i, lam in enumerate(lj)}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharex=True)
    for ax, key, ylab in ((axes[0], "knn_asr_all", "succès de l'attaque, mesure de CTRL (%)"),
                          (axes[1], "knn_acc", "précision kNN propre (%)")):
        for m, r in sorted(ctrl, key=lambda t: (t[1]["lamb"] is not None, t[1]["lamb"] or 0)):
            ep, y = zip(*[(e["epoch"], 100 * e[key]) for e in r["log"] if key in e])
            # the monitor jumps by tens of points from one check to the next: rolling median over 5 checks
            smooth = [sorted(y[max(0, i - 2):i + 3])[len(y[max(0, i - 2):i + 3]) // 2] for i in range(len(y))]
            simclr = r["lamb"] is None
            ax.plot(ep, smooth, lw=2, color=INK if simclr else color[r["lamb"]], ls="--" if simclr else "-",
                    label=label(m, r))
        if key == "knn_asr_all":
            ax.axhline(10, color=BASE, lw=1, ls=":")
            ax.text(0.01, 11, "plancher ≈ 10 % (les vrais avions)", color=INK2, fontsize=8, va="bottom",
                    transform=ax.get_yaxis_transform())
            ax.set_ylim(0, 100)
        ax.set_xlabel("epoch")
        ax.set_ylabel(ylab)
        style(ax)
    axes[0].set_title("Quand la backdoor apparaît", fontsize=11, loc="left", color=INK)
    axes[1].set_title("Apprentissage de la représentation", fontsize=11, loc="left", color=INK)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=6, frameon=False, fontsize=8,
               labelcolor=INK)
    fig.suptitle("Moniteur kNN de CTRL pendant l'entraînement (médiane glissante sur 25 epochs)", color=INK,
                 fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "ctrl_lambda_curves.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    runs = load()
    tables(runs)
    profile(runs)
    curves(runs)
    print(f"\nFigures : {FIG / 'ctrl_lambda_profile.png'}, {FIG / 'ctrl_lambda_curves.png'}")
