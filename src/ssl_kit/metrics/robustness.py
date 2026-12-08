"""Robustness to corruptions: CE, mCE, Relative mCE, with seen and unseen corruptions kept apart.
Normalized by our LeJEPA trained on clean data.

Hendrycks & Dietterich (2019), section 3: E = 1 - accuracy, summed over the 5 severities, then
- CE(c)          = sum_s E(model, c, s) / sum_s E(ref, c, s)
- Relative CE(c) = sum_s [E(model, c, s) - E(model, clean)] / sum_s [E(ref, c, s) - E(ref, clean)]
- mCE, Relative mCE: means over the 15 corruptions of the benchmark (corrupt.SEEN); the 4 validation ones apart.
The paper normalizes by AlexNet; here ref is our model trained on the clean train (same method, same seed), so
ref has CE = 100 by construction and CE < 100 means more robust than it.
Inputs are eval.json dicts (evaluate.py), in % in the outputs.
"""

import numpy as np

from .. import corrupt

LEVELS = (1, 2, 3, 4, 5)
MIN_DROP = 0.02  # mean drop of ref under which the Relative CE is not defined (the ratio would explode)
CHANCE = 0.1  # 10 Imagenette classes


def acc(ev, c=None, s=0, metric="linear"):
    """Accuracy of an eval.json on the test corrupted by c at severity s. s = 0: the clean test."""
    return ev["clean"][metric] if s == 0 else ev["corrupted"][c][str(s)][metric]


def retention(a, clean, chance=CHANCE):
    """Share of the clean accuracy kept under corruption, counted above chance: 1 = all of it, 0 = chance.

    The plain ratio a / clean leaves a model at chance with chance / clean, more for a less accurate model.
    Works on floats and numpy arrays; a and clean in the same unit as chance.
    """
    return (a - chance) / (clean - chance)


def ce(ev, ref, c, metric="linear"):
    return 100 * sum(1 - acc(ev, c, s, metric) for s in LEVELS) / sum(1 - acc(ref, c, s, metric) for s in LEVELS)


def rel_ce(ev, ref, c, metric="linear"):
    drop = sum(acc(ev, c, 0, metric) - acc(ev, c, s, metric) for s in LEVELS)
    base = sum(acc(ref, c, 0, metric) - acc(ref, c, s, metric) for s in LEVELS)
    return 100 * drop / base if base > MIN_DROP * len(LEVELS) else np.nan


def summary(ev, ref, metric="linear"):
    """mCE and Relative mCE over the 15 benchmark corruptions and over the 4 validation ones, plus per corruption."""
    per = {c: {"ce": ce(ev, ref, c, metric), "rel_ce": rel_ce(ev, ref, c, metric)} for c in corrupt.SEEN + corrupt.UNSEEN}

    def mean(cs, k):
        return float(np.nanmean([per[c][k] for c in cs]))

    return {"clean": 100 * acc(ev, metric=metric),
            "mce": mean(corrupt.SEEN, "ce"), "rel_mce": mean(corrupt.SEEN, "rel_ce"),
            "mce_val": mean(corrupt.UNSEEN, "ce"), "rel_mce_val": mean(corrupt.UNSEEN, "rel_ce"),
            "per_corruption": per}
