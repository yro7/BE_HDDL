"""Impact of the chance-corrected retention on every retention number written in the report and the READMEs.

raw = acc / clean (main), corrected = (acc - 0.1) / (clean - 0.1) (ssl_kit.metrics.robustness.retention).
The raw column must equal the number written on main: it shows which computation each number comes from.
The deck's numbers were listed by oral/oral.ipynb run with ORAL_LAX=1 before its check strings moved to the corrected
values (commit 7c8b552): each false check was a deck number that changes. Since then the notebook passes, and
retention_impact.md keeps that list; `git diff main -- oral/oral.ipynb` shows the same changes in the check strings.

Run from the repository root: python rapport/retention_impact.py > rapport/retention_impact.md (at 7c8b552 for the
deck section).
"""
import itertools
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
E1 = ROOT / "experiments" / "train_and_evaluate_on_corruptions" / "results" / "runs"
NOJ = ROOT / "experiments" / "color_jitter_and_robustness" / "results" / "runs" / "lejepa_nojitter"
SIG = ROOT / "experiments" / "sigreg_and_robustness" / "results" / "runs"
VITH = ROOT / "annexes" / "exp_4_pretrained_vith" / "results" / "runs"
EXP5 = ROOT / "annexes" / "exp_5_exposure_vs_views" / "results" / "runs" / "lejepa_nojitter"
CHANCE = 0.1
SEVS = (1, 2, 3, 4, 5)
NOISES = ["gaussian_noise", "shot_noise", "impulse_noise"]
SEEN = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
        "snow", "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression"]
FAMILIES = {"bruits": NOISES, "flous": ["defocus_blur", "glass_blur", "motion_blur", "zoom_blur"],
            "météo": ["snow", "frost", "fog", "brightness"],
            "numérique": ["contrast", "elastic_transform", "pixelate", "jpeg_compression"]}
LAMBDA = {"0,005": (SIG, "lamb0.005"), "0,02": (E1 / "lejepa", None), "0,08": (SIG, "lamb0.08")}


def evals(d, run, seeds=(0, 1)):
    if seeds is None:
        return [json.loads((d / f"{run}.eval.json").read_text())]
    return [json.loads((d / f"{run}_s{s}.eval.json").read_text()) for s in seeds]


def per_seed(d, run, cors, sevs=SEVS, kind="raw", seeds=(0, 1)):
    """Retention (%) of each seed, mean over cors x sevs."""
    out = []
    for e in evals(d, run, seeds):
        a, c0 = np.mean([e["corrupted"][c][str(s)]["linear"] for c in cors for s in sevs]), e["clean"]["linear"]
        out.append(100 * (a / c0 if kind == "raw" else (a - CHANCE) / (c0 - CHANCE)))
    return out


def R(d, run, cors, sevs=SEVS, kind="raw", seeds=(0, 1)):
    return float(np.mean(per_seed(d, run, cors, sevs, kind, seeds)))


def lam(name, train="p0"):
    d, prefix = LAMBDA[name]
    return d, (train if prefix is None else f"{prefix}_{train}")


ROWS = []  # (where, what, shown on main, f(kind) -> value)


def row(where, what, shown, f):
    ROWS.append((where, what, shown, f))


# ---- report (rapport/Executive_Summary.tex)
T = "rapport l.106"
row(T, "LeJEPA, bruit gaussien sév. 5, train propre", "37", lambda k: R(E1 / "lejepa", "p0", ["gaussian_noise"], (5,), k))
row(T, "LeJEPA, bruit gaussien sév. 5, train bruité", "96",
    lambda k: R(E1 / "lejepa", "gaussian_noise_sev5_p1", ["gaussian_noise"], (5,), k))
T = "rapport l.121"
row(T, "bruits : part de la cible, recette MAE (MAE latent − MAE)", "7",
    lambda k: R(E1 / "mae_latent", "p0", NOISES, kind=k) - R(E1 / "mae", "p0", NOISES, kind=k))
row(T, "bruits : part de la cible, recette I-JEPA (I-JEPA − I-JEPA pixels)", "11",
    lambda k: R(E1 / "ijepa", "p0", NOISES, kind=k) - R(E1 / "ijepa_pixels", "p0", NOISES, kind=k))
row(T, "bruits : écart total I-JEPA − MAE", "24",
    lambda k: R(E1 / "ijepa", "p0", NOISES, kind=k) - R(E1 / "mae", "p0", NOISES, kind=k))
T = "README color_jitter l.5 (rapport l.127 : contraste)"
for lab, d, run in (("LeJEPA", E1 / "lejepa", "p0"), ("LeJEPA sans jitter", NOJ, "p0"), ("I-JEPA", E1 / "ijepa", "p0")):
    for c, shown in zip(("contrast", "fog", "brightness", "frost"),
                        {"LeJEPA": ("95", "79", "99", "77"), "LeJEPA sans jitter": ("41", "48", "79", "48"),
                         "I-JEPA": ("38", "45", None, None)}[lab]):
        if shown:
            row(T, f"{lab}, {c}", shown, lambda k, d=d, run=run, c=c: R(d, run, [c], kind=k))
T = "README color_jitter l.33"
row(T, "bruits : points perdus sans jitter", "8",
    lambda k: R(E1 / "lejepa", "p0", NOISES, kind=k) - R(NOJ, "p0", NOISES, kind=k))
T = "rapport l.133-134, README sigreg l.31"
row(T, "contraste, le plus bas des 3 λ", "94", lambda k: min(R(*lam(n), ["contrast"], kind=k) for n in LAMBDA))
row(T, "contraste, le plus haut des 3 λ", "95", lambda k: max(R(*lam(n), ["contrast"], kind=k) for n in LAMBDA))
row(T, "brouillard, λ = 0,005", "81,5", lambda k: R(*lam("0,005"), ["fog"], kind=k))
row(T, "brouillard, λ = 0,08", "76,2", lambda k: R(*lam("0,08"), ["fog"], kind=k))
row(T, "bruits, λ = 0,005", "72,2", lambda k: R(*lam("0,005"), NOISES, kind=k))
row(T, "bruits, λ = 0,08", "66,2", lambda k: R(*lam("0,08"), NOISES, kind=k))
row(T, "« by 5 to 6 points » : baisse au brouillard", "5",
    lambda k: R(*lam("0,005"), ["fog"], kind=k) - R(*lam("0,08"), ["fog"], kind=k))
row(T, "« by 5 to 6 points » : baisse aux bruits", "6",
    lambda k: R(*lam("0,005"), NOISES, kind=k) - R(*lam("0,08"), NOISES, kind=k))
row(T, "« 30.5 for the colour jitter on fog »", "30,5",
    lambda k: R(E1 / "lejepa", "p0", ["fog"], kind=k) - R(NOJ, "p0", ["fog"], kind=k))
T = "figure levers.pdf (rapport)"
row(T, "panneau 3 : LeJEPA sans jitter, contraste sév. 5", "16", lambda k: R(NOJ, "p0", ["contrast"], (5,), k))
row(T, "panneau 3 : LeJEPA, contraste sév. 5", "86", lambda k: R(E1 / "lejepa", "p0", ["contrast"], (5,), k))

# ---- READMEs
T = "README color_jitter l.31"
for c, shown in (("contrast", "54"), ("fog", "30"), ("frost", "29"), ("brightness", "20")):
    row(T, f"points perdus sans jitter, {c}", shown,
        lambda k, c=c: R(E1 / "lejepa", "p0", [c], kind=k) - R(NOJ, "p0", [c], kind=k))
T = "README color_jitter l.32"
for c in ("contrast", "fog"):
    row(T, f"sév. 5, {c} : LeJEPA sans jitter", None, lambda k, c=c: R(NOJ, "p0", [c], (5,), k))
    row(T, f"sév. 5, {c} : I-JEPA", None, lambda k, c=c: R(E1 / "ijepa", "p0", [c], (5,), k))
T = "README sigreg l.5"
row(T, "LeJEPA, contraste sév. 5", "86", lambda k: R(E1 / "lejepa", "p0", ["contrast"], (5,), k))
row(T, "MAE, contraste sév. 5", "22", lambda k: R(E1 / "mae", "p0", ["contrast"], (5,), k))
row(T, "I-JEPA, contraste sév. 5", "21", lambda k: R(E1 / "ijepa", "p0", ["contrast"], (5,), k))
T = "README sigreg, tableau"
for n in LAMBDA:
    for train, tl in (("p0", "propre"), ("gaussian_noise_sev5_p1", "bruit gaussien")):
        for cl, cors in (("contraste", ["contrast"]), ("brouillard", ["fog"]), ("3 bruits", NOISES),
                         ("15 corruptions", SEEN)):
            row(T, f"λ = {n}, train {tl}, {cl}", None, lambda k, n=n, train=train, cors=cors: R(*lam(n, train), cors, kind=k))
T = "README sigreg l.31"
for i in (0, 1):
    row(T, f"brouillard, baisse 0,005 → 0,08, seed {i}", ("4,0", "6,7")[i],
        lambda k, i=i: per_seed(*lam("0,005"), ["fog"], kind=k)[i] - per_seed(*lam("0,08"), ["fog"], kind=k)[i])
    row(T, f"bruits, baisse 0,005 → 0,08, seed {i}", ("3,6", "8,4")[i],
        lambda k, i=i: per_seed(*lam("0,005"), NOISES, kind=k)[i] - per_seed(*lam("0,08"), NOISES, kind=k)[i])
row(T, "15 corruptions, λ = 0,005", "79,2", lambda k: R(*lam("0,005"), SEEN, kind=k))
row(T, "15 corruptions, λ = 0,08", "77,7", lambda k: R(*lam("0,08"), SEEN, kind=k))
row(T, "sévérité par sévérité : écart max entre les λ", "8,4",
    lambda k: max(np.ptp([R(*lam(n), cors, (s,), k) for n in LAMBDA]) for s in SEVS
                  for cors in (["contrast"], ["fog"], NOISES)))
T = "README noise_impact, tableau (bruit gaussien sév. 5, en fraction)"
for m, shown in (("lejepa", "0,37"), ("ijepa", "0,40"), ("mae", "0,27"), ("ijepa_pixels", "0,38"), ("mae_latent", "0,24")):
    row(T, m, shown, lambda k, m=m: R(E1 / m, "p0", ["gaussian_noise"], (5,), k) / 100)
row("README noise_impact l.35", "LeJEPA train bruité, bruit gaussien sév. 5 (fraction)", "0,96",
    lambda k: R(E1 / "lejepa", "gaussian_noise_sev5_p1", ["gaussian_noise"], (5,), k) / 100)
T = "README train_and_evaluate, tableau"
for m in ("mae", "mae_latent", "ijepa_pixels", "ijepa"):
    row(T, f"{m}, 15 corruptions", None, lambda k, m=m: R(E1 / m, "p0", SEEN, kind=k))
    for fam in ("bruits", "flous", "météo"):
        row(T, f"{m}, {fam}", None, lambda k, m=m, fam=fam: R(E1 / m, "p0", FAMILIES[fam], kind=k))
row("README train_and_evaluate l.74", "flous : I-JEPA pixels − MAE", "+22",
    lambda k: R(E1 / "ijepa_pixels", "p0", FAMILIES["flous"], kind=k) - R(E1 / "mae", "p0", FAMILIES["flous"], kind=k))
T = "README vith, tableau (1 seed)"
for m in ("mae", "ijepa"):
    row(T, f"{m} ViT-H, 15 corruptions", None, lambda k, m=m: R(VITH, f"{m}_vith14_in1k", SEEN, kind=k, seeds=None))
    for fam, cors in FAMILIES.items():
        row(T, f"{m} ViT-H, {fam}", None, lambda k, m=m, cors=cors: R(VITH, f"{m}_vith14_in1k", cors, kind=k, seeds=None))
row("README vith l.33", "ViT-H, I-JEPA − MAE, météo (le plus petit des 4)", "+7",
    lambda k: min(R(VITH, "ijepa_vith14_in1k", [c], kind=k, seeds=None) - R(VITH, "mae_vith14_in1k", [c], kind=k, seeds=None)
                  for c in FAMILIES["météo"]))
row("README vith l.33", "ViT-H, I-JEPA − MAE, météo (le plus grand des 4)", "+18",
    lambda k: max(R(VITH, "ijepa_vith14_in1k", [c], kind=k, seeds=None) - R(VITH, "mae_vith14_in1k", [c], kind=k, seeds=None)
                  for c in FAMILIES["météo"]))

T = "README exp_5, tableau et l.47-50"
FROZEN = "contrast_sev5_p0.5"
for lab, d, run in (("jitter, train propre", E1 / "lejepa", "p0"), ("jitter, contraste figé", E1 / "lejepa", FROZEN),
                    ("sans jitter, train propre", NOJ, "p0"), ("sans jitter, contraste figé", EXP5, FROZEN)):
    row(T, f"{lab}, contraste", None, lambda k, d=d, run=run: R(d, run, ["contrast"], kind=k))
    row(T, f"{lab}, contraste sév. 5", None, lambda k, d=d, run=run: R(d, run, ["contrast"], (5,), k))
    row(T, f"{lab}, brouillard", None, lambda k, d=d, run=run: R(d, run, ["fog"], kind=k))


def fmt(x, sign=False):
    """French decimal comma; 2 decimals for fractions (|x| < 1.5), 1 for percentages."""
    s = f"{x:{'+' if sign else ''}.{2 if abs(x) < 1.5 and not sign else 1}f}"
    return s.replace(".", ",")


def deck():
    """The false checks of oral.ipynb's audit (run with ORAL_LAX=1): (slide, what, corrected value, shown on the deck)."""
    nb = json.loads((ROOT / "oral" / "oral.ipynb").read_text())
    text = "".join("".join(o.get("text", "")) for c in nb["cells"] if c["cell_type"] == "code"
                   for o in c.get("outputs", []))
    out = []
    for line in text[text.rindex(" vérifications, "):].splitlines()[1:]:
        if not line.startswith("  slide "):
            continue
        head, _, rest = line[len("  slide "):].partition(" · ")
        what, _, res = rest.rpartition(" : résultats ")
        value, _, shown = res.partition(", slide « ")
        shown = shown.rstrip("»").strip()
        if value == "None":  # a claim, not a number: shown holds what the results give
            value, shown = f"fausse ({shown})", "affirmation"
        else:
            value = f"{float(value):.1f}".replace(".", ",")
        out.append((head, what, value, shown))
    return out


print("# Impact de la rétention corrigée du hasard\n")
print("Brute = précision corrompue ÷ précision propre (main). Corrigée = (précision corrompue − 10 %) ÷ "
      "(précision propre − 10 %). Généré par `python rapport/retention_impact.py`.\n")
D = deck()
print(f"## Deck : {len(D)} chiffres ou affirmations à changer\n")
print("Les vérifications fausses de `oral/oral.ipynb` exécuté sur cette branche avec `ORAL_LAX=1` : la slide (ou ses notes) "
      "dit le chiffre de main, la rétention corrigée donne l'autre.\n")
print("| slide | quoi | sur le deck | corrigée |")
print("|---|---|---|---|")
for s, what, value, shown in D:
    print(f"| {s} | {what} | {shown} | {value} |")
print("\n## Rapport et README\n")
print("La colonne brute redonne le chiffre écrit sur main : elle montre de quel calcul vient chaque chiffre.\n")
print("| où | quoi | écrit sur main | brute | corrigée | écart |")
print("|---|---|---|---|---|---|")
for where, what, shown, f in ROWS:
    raw, cor = f("raw"), f("corrected")
    print(f"| {where} | {what} | {shown or ''} | {fmt(raw)} | {fmt(cor)} | {fmt(cor - raw, True)} |")

# ---- every pairwise order between the five models trained on clean images, raw against corrected
MODELS = ("lejepa", "ijepa", "mae", "ijepa_pixels", "mae_latent")
ALL = list(evals(E1 / "lejepa", "p0")[0]["corrupted"])
flips, n = [], 0
for c in ALL:
    for sevs in [(s,) for s in SEVS] + [SEVS]:
        v = {k: {m: R(E1 / m, "p0", [c], sevs, k) for m in MODELS} for k in ("raw", "corrected")}
        for a, b in itertools.combinations(MODELS, 2):
            n += 1
            if np.sign(v["raw"][a] - v["raw"][b]) != np.sign(v["corrected"][a] - v["corrected"][b]):
                flips.append((c, "1-5" if len(sevs) > 1 else str(sevs[0]), a, b, v["raw"][a], v["raw"][b],
                              v["corrected"][a], v["corrected"][b]))
print(f"\n## Ordres entre modèles qui s'inversent\n\n5 modèles entraînés propres, 19 corruptions, sévérités 1 à 5 "
      f"et leur moyenne : {len(flips)} paires inversées sur {n}.\n")
print("| corruption | sév. | A | B | brute A / B | corrigée A / B |")
print("|---|---|---|---|---|---|")
for c, s, a, b, ra, rb, ca, cb in flips:
    print(f"| {c} | {s} | {a} | {b} | {fmt(ra)} / {fmt(rb)} | {fmt(ca)} / {fmt(cb)} |")
