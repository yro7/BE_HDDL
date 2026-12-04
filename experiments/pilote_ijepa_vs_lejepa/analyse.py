"""I-JEPA (Mehdi, origin/ijepa results) against LeJEPA (this pilot), same data, backbone, epochs, noise and test.

  bash scripts/py.sh experiments/pilote_ijepa_vs_lejepa/analyse.py [--patch 4] [--probe linear|linear_mehdi]

Prints markdown tables. I-JEPA numbers are read with git show, the branch is never checked out.
"""

import argparse
import json
import subprocess

import numpy as np
from common import HERE, SEEN, UNSEEN

NOISES = ("gaussian_noise", "shot_noise", "impulse_noise")
REST = tuple(c for c in SEEN if c not in NOISES)


def ijepa(path, group):
    """One dict per seed: clean, acc[c] = 5 severities (Mehdi's linear probe)."""
    d = json.loads(subprocess.run(["git", "show", f"origin/ijepa:{path}"], capture_output=True, text=True,
                                  check=True, cwd=HERE).stdout)
    return [{"clean": g["clean_acc"], "acc": {c: np.array(v["acc"]) for c, v in g["per_corruption"].items()}}
            for g in d["groups"][group]]


def lejepa(name, probe):
    f = HERE / "results" / "c10c" / f"{name}.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    return {"clean": d["clean"][probe], "rankme": d["clean"]["rankme"],
            "acc": {c: np.array([d["corrupted"][c][str(s)][probe] for s in range(1, 6)]) for c in d["corrupted"]},
            "inv": {c: np.array([d["corrupted"][c][str(s)]["invariance"] for s in range(1, 6)]) for c in d["corrupted"]},
            "floor": d["clean"]["invariance_floor"]}


def mean_acc(m, cs):
    return float(np.mean([m["acc"][c] for c in cs]))


def ce(m, ref, cs, relative=False):
    """mCE (Hendrycks) over cs against ref, in %. relative: errors counted from each model's own clean error."""
    out = []
    for c in cs:
        e, er = 1 - m["acc"][c], 1 - ref["acc"][c]
        if relative:
            e, er = e - (1 - m["clean"]), er - (1 - ref["clean"])
        out.append(e.sum() / er.sum())
    return 100 * float(np.mean(out))


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def fmt(xs, scale=100, nd=1):
    xs = np.atleast_1d(xs)
    if len(xs) == 1:
        return f"{scale * xs[0]:.{nd}f}"
    return f"{scale * xs.mean():.{nd}f} ± {scale * xs.std(ddof=1):.{nd}f}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--probe", default="linear", choices=["linear", "linear_mehdi", "knn"])
    a = ap.parse_args()
    stem = f"vits{a.patch}_e{a.epochs}"

    models = {
        "I-JEPA 100 ep, propre": ijepa("results/robustness_e100.json", "clean"),
        "I-JEPA 100 ep, bruité": ijepa("results/robustness_e100.json", "gaussian"),
        "I-JEPA 300 ep, propre": ijepa("results/robustness.json", "baseline"),
        "I-JEPA 300 ep, bruité": ijepa("results/robustness.json", "noisy_gaussian_s5"),
    }
    for p, label in ((0, "propre"), (1, "bruité")):
        ms = [m for s in range(5) if (m := lejepa(f"{stem}_p{p}_s{s}", a.probe))]
        if ms:
            models[f"LeJEPA {a.epochs} ep, {label}"] = ms
    if a.patch == 4 and (m := lejepa("exp0_vits4_e200_p0_s0", a.probe)):  # eval_exp0.py: same recipe, 200 epochs
        models["LeJEPA 200 ep, propre"] = [m]
    ref = models["I-JEPA 100 ep, propre"][0]

    print(f"\nSonde : {a.probe}. LeJEPA = ViT-S/{a.patch}. Moyenne ± écart-type sur les seeds quand il y en a plusieurs.\n")
    print("| modèle | seeds | propre | bruit gaussien s1 → s5 | moy. 15 corr. | moy. 3 bruits | moy. 12 autres | mCE | Rel. mCE |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name, ms in models.items():
        clean = np.array([m["clean"] for m in ms])
        g = np.mean([m["acc"]["gaussian_noise"] for m in ms], 0)
        row = [name, str(len(ms)), fmt(clean), " / ".join(f"{100 * v:.1f}" for v in g),
               fmt(np.array([mean_acc(m, SEEN) for m in ms])), fmt(np.array([mean_acc(m, NOISES) for m in ms])),
               fmt(np.array([mean_acc(m, REST) for m in ms])),
               fmt(np.array([ce(m, ref, SEEN) for m in ms]), 1, 0), fmt(np.array([ce(m, ref, SEEN, True) for m in ms]), 1, 0)]
        print("| " + " | ".join(row) + " |")

    print("\n(a) Coût sur le propre d'un train 100 % bruité (gaussien s5, σ = 0,10)\n")
    print("| | propre | bruité | perte (pts) | perte relative |")
    print("|---|---|---|---|---|")
    for arch, ep in (("I-JEPA", 100), ("I-JEPA", 300), ("LeJEPA", a.epochs)):
        c, n = models.get(f"{arch} {ep} ep, propre"), models.get(f"{arch} {ep} ep, bruité")
        if not c or not n:
            continue
        c, n = np.mean([m["clean"] for m in c]), np.mean([m["clean"] for m in n])
        print(f"| {arch} {ep} ep | {100 * c:.1f} | {100 * n:.1f} | {100 * (n - c):+.1f} | {100 * (n - c) / c:+.1f} % |")

    print("\n(b) Bruit gaussien au test : ce que garde le modèle propre, ce que rend le train bruité\n")
    print("| | chute s1 (pts) | chute s5 (pts) | s5 / propre | gain du train bruité à s5 (pts) |")
    print("|---|---|---|---|---|")
    for arch, ep in (("I-JEPA", 100), ("I-JEPA", 300), ("LeJEPA", a.epochs), ("LeJEPA", 200)):
        c, n = models.get(f"{arch} {ep} ep, propre"), models.get(f"{arch} {ep} ep, bruité")
        if not c:
            continue
        clean = np.mean([m["clean"] for m in c])
        g = np.mean([m["acc"]["gaussian_noise"] for m in c], 0)
        gain = f"{100 * (np.mean([m['acc']['gaussian_noise'][4] for m in n]) - g[4]):+.1f}" if n else "–"
        print(f"| {arch} {ep} ep | {100 * (g[0] - clean):+.1f} | {100 * (g[4] - clean):+.1f} | {g[4] / clean:.2f} | {gain} |")

    # effective robustness: LeJEPA clean-trained checkpoints, logit-logit line (Taori et al. 2020)
    pts = []
    for s in range(5):
        for e in (5, 10, 25, 50, None):
            m = lejepa(f"{stem}_p0_s{s}" + (f"_e{e}" if e else ""), a.probe)
            if m:
                pts.append((m["clean"], mean_acc(m, SEEN), mean_acc(m, NOISES), mean_acc(m, REST)))
    if len(pts) >= 3:
        P = np.array(pts)
        print(f"\nRobustesse effective : droite logit-logit sur {len(P)} checkpoints LeJEPA propres "
              f"(propre de {100 * P[:, 0].min():.1f} à {100 * P[:, 0].max():.1f})\n")
        print("| modèle | propre | écart à la droite, 15 corr. (pts) | 3 bruits (pts) | 12 autres (pts) |")
        print("|---|---|---|---|---|")
        fits = [np.polyfit(logit(P[:, 0]), logit(P[:, k]), 1) for k in (1, 2, 3)]
        for name, ms in models.items():
            r = []
            for cs, f in ((SEEN, fits[0]), (NOISES, fits[1]), (REST, fits[2])):
                d = [mean_acc(m, cs) - sigmoid(np.polyval(f, logit(m["clean"]))) for m in ms]
                r.append(fmt(np.array(d)))
            print(f"| {name} | {fmt(np.array([m['clean'] for m in ms]))} | {r[0]} | {r[1]} | {r[2]} |")
        spread = [100 * np.std(P[:, k] - sigmoid(np.polyval(f, logit(P[:, 0]))), ddof=1) for k, f in zip((1, 2), fits)]
        print(f"\npentes (logit) : 15 corr. {fits[0][0]:.2f}, 3 bruits {fits[1][0]:.2f} ; "
              f"écart-type des checkpoints autour de la droite : {spread[0]:.1f} et {spread[1]:.1f} pts")

    le = models.get(f"LeJEPA {a.epochs} ep, propre")
    if le:
        inv = np.mean([m["inv"]["gaussian_noise"] for m in le], 0)
        print(f"\nLeJEPA propre, invariance au bruit gaussien s1 → s5 : {' / '.join(f'{v:.2f}' for v in inv)} "
              f"(plancher {np.mean([m['floor'] for m in le]):.2f}), RankMe {np.mean([m['rankme'] for m in le]):.0f}")
    ln = models.get(f"LeJEPA {a.epochs} ep, bruité")
    if ln:
        inv = np.mean([m["inv"]["gaussian_noise"] for m in ln], 0)
        print(f"LeJEPA bruité, invariance au bruit gaussien s1 → s5 : {' / '.join(f'{v:.2f}' for v in inv)}")
