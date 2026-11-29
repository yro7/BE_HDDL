"""Robustesse aux corruptions : CE, Relative CE, mCE, Relative mCE, avec corruptions vues et non vues séparées.
Normalisés par notre I-JEPA entraîné sur données propres (la référence), pas par AlexNet (voir docs/DEFINITIONS.md).

Entrées : `errors[corruption]` = erreur (1 - accuracy) aux 5 sévérités, et `clean` = erreur sur le test propre.
Formules de Hendrycks & Dietterich 2019 ; le dépôt officiel (hendrycks/robustness) ne calcule que l'erreur moyenne
sur les sévérités (np.mean), la normalisation par AlexNet n'y est que dans un tableur.
"""
import numpy as np

# 15 corruptions du benchmark, 4 de validation (le papier dit de ne pas régler dessus)
BENCHMARK = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
             "snow", "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression"]
VALIDATION = ["speckle_noise", "gaussian_blur", "spatter", "saturate"]

# Relative CE : on exclut une corruption dont l'excès d'erreur moyen de la référence est sous ce seuil (dénominateur ~ 0)
MIN_REF_EXCESS = 0.02


def error_from_eval(ev: dict, probe: str = "linear"):
    """(erreur propre, {corruption: tableau des 5 erreurs}) depuis un eval_target.json."""
    clean = 1.0 - ev["clean"][probe]
    errs = {c: np.array([1.0 - r[probe] for r in rows]) for c, rows in ev["cifar10c"].items()}
    return clean, errs


def ce(err: np.ndarray, ref_err: np.ndarray) -> float:
    return float(err.sum() / ref_err.sum())


def relative_ce(err, clean, ref_err, ref_clean):
    """None si le dénominateur est trop proche de 0."""
    if (ref_err - ref_clean).mean() < MIN_REF_EXCESS:
        return None
    return float((err - clean).sum() / (ref_err - ref_clean).sum())


def reference(runs: list):
    """Référence = moyenne des erreurs des runs propres (seeds) : (erreur propre, {corruption: erreurs})."""
    cleans, errs = zip(*[error_from_eval(r) for r in runs])
    return float(np.mean(cleans)), {c: np.mean([e[c] for e in errs], axis=0) for c in errs[0]}


def summarize(ev: dict, ref_clean: float, ref_errs: dict, seen: list) -> dict:
    """CE et Relative CE par corruption, puis mCE et Relative mCE pour : vue (`seen`, lue dans les données d'entraînement du run), non vue (benchmark), validation."""
    clean, errs = error_from_eval(ev)
    per = {}
    for c, e in errs.items():
        per[c] = {"ce": ce(e, ref_errs[c]), "rel_ce": relative_ce(e, clean, ref_errs[c], ref_clean),
                  "acc": [1.0 - x for x in e]}
    groups = {"seen": seen, "unseen": [c for c in BENCHMARK if c not in seen], "validation": VALIDATION}
    out = {"clean_acc": 1.0 - clean, "per_corruption": per}
    for g, names in groups.items():
        out[f"mce_{g}"] = float(np.mean([per[c]["ce"] for c in names])) if names else None
        rel = [per[c]["rel_ce"] for c in names if per[c]["rel_ce"] is not None]
        out[f"rel_mce_{g}"] = float(np.mean(rel)) if rel else None
        out[f"rel_mce_{g}_excluded"] = [c for c in names if per[c]["rel_ce"] is None]
    g = errs["gaussian_noise"]
    out["rel_drop_gaussian_s5"] = float((out["clean_acc"] - (1.0 - g[4])) / out["clean_acc"])
    return out
