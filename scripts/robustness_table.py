"""Calcule CE, Relative CE, mCE et Relative mCE depuis les eval_target.json.
Usage : bash scripts/py.sh scripts/robustness_table.py --ref baseline_clean_s0 baseline_clean_s1 baseline_clean_s2 \
            --group baseline=baseline_clean_s0,baseline_clean_s1,baseline_clean_s2 --group noisy_gaussian_s5=noisy_gaussian_s5_s0
Écrit results/robustness.json et results/robustness.md.
"""
import argparse
import json

import numpy as np
import yaml

from ijepa_kit import data as D
from ijepa_kit.metrics.robustness import BENCHMARK, VALIDATION, reference, summarize
from ijepa_kit.runs import results_dir


def ms(vals):
    v = [x for x in vals if x is not None]
    if not v:
        return "n/a"
    return f"{100 * np.mean(v):.1f}" + (f" +- {100 * np.std(v):.1f}" if len(v) > 1 else "")


def seen_of(run):
    """Corruption vue à l'entraînement d'un run : lue dans meta.json du jeu d'entraînement (vide pour le jeu propre)."""
    name = yaml.safe_load(open(results_dir(run) / "config.yaml"))["data"]["name"]
    return [] if name == "cifar10" else [json.load(open(D.data_root() / name / "meta.json"))["corruption"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", nargs="+", required=True)
    ap.add_argument("--group", action="append", required=True, help="nom=run1,run2")
    args = ap.parse_args()

    load = lambda r: json.load(open(results_dir(r) / "eval_target.json"))
    ref_clean, ref_errs = reference([load(r) for r in args.ref])
    S = {}
    for g in args.group:
        name, runs = g.split("=")
        S[name] = [summarize(load(r), ref_clean, ref_errs, seen_of(r)) for r in runs.split(",")]
    seen_by_group = {g.split("=")[0]: sorted({c for r in g.split("=")[1].split(",") for c in seen_of(r)}) for g in args.group}

    lines = ["# Robustesse (sonde linéaire, référence = I-JEPA propre moyenné sur " + ", ".join(args.ref) + ")", "",
             "Valeurs en %, moyenne +- écart-type sur les seeds du groupe (pas d'écart-type si une seule seed).",
             "CE < 100 : plus robuste que la référence. La référence n'est pas à 100 pour chaque seed, seulement en moyenne.", "",
             "| Modèle (corruption vue) | seeds | acc. propre | chute relative gaussien s5 | mCE vu | mCE non vu | RelmCE vu | RelmCE non vu | mCE validation (4) | RelmCE validation (4) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for n, L in S.items():
        lines.append(f"| {n} ({', '.join(seen_by_group[n]) or 'aucune'}) | {len(L)} | {ms([s['clean_acc'] for s in L])} | {ms([s['rel_drop_gaussian_s5'] for s in L])} | "
                     f"{ms([s['mce_seen'] for s in L])} | {ms([s['mce_unseen'] for s in L])} | "
                     f"{ms([s['rel_mce_seen'] for s in L])} | {ms([s['rel_mce_unseen'] for s in L])} | "
                     f"{ms([s['mce_validation'] for s in L])} | {ms([s['rel_mce_validation'] for s in L])} |")
    ex = sorted({c for L in S.values() for s in L for c in s["rel_mce_unseen_excluded"] + s["rel_mce_validation_excluded"]})
    lines += ["", f"Corruptions exclues du Relative mCE (excès d'erreur de la référence < 2 points) : {', '.join(ex) or 'aucune'}.", "",
              "## CE par corruption (moyenne sur les seeds)", "", "| Corruption | " + " | ".join(S) + " |", "|---|" + "---|" * len(S)]
    for c in BENCHMARK + VALIDATION:
        tag = " (validation)" if c in VALIDATION else ""
        lines.append(f"| {c}{tag} | " + " | ".join(ms([s["per_corruption"][c]["ce"] for s in L]) for L in S.values()) + " |")
    lines += ["", "## Accuracy par sévérité, bruit gaussien (moyenne sur les seeds)", "", "| Modèle | s1 | s2 | s3 | s4 | s5 |", "|---|---|---|---|---|---|"]
    for n, L in S.items():
        a = np.mean([s["per_corruption"]["gaussian_noise"]["acc"] for s in L], axis=0)
        lines.append(f"| {n} | " + " | ".join(f"{100 * x:.1f}" for x in a) + " |")
    d = results_dir("")
    (d / "robustness.md").write_text("\n".join(lines) + "\n")
    json.dump({"ref": args.ref, "groups": S}, open(d / "robustness.json", "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
