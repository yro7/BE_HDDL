"""The README table: retention of LeJEPA with and without color jitter, and of I-JEPA, all trained on clean images.

Retention = (corrupted linear-probe accuracy - chance) / (clean accuracy - chance), chance = 10 %, same model,
mean of severities 1 to 5 unless
"s5". Each cell: mean of the 2 seeds, then seed 0 and seed 1.
"""
import json
from pathlib import Path

import numpy as np

CHANCE = 0.1  # 10 classes, as ssl_kit.metrics.robustness.retention
HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "train_and_evaluate_on_corruptions" / "results" / "runs"
MODELS = {"LeJEPA": BASE / "lejepa", "LeJEPA sans jitter": HERE / "results" / "runs" / "lejepa_nojitter",
          "I-JEPA": BASE / "ijepa"}
SEEN = ("gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur",
        "zoom_blur", "snow", "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate",
        "jpeg_compression")
ROWS = {"précision propre (%)": "clean", "contraste": "contrast", "brouillard": "fog", "luminosité": "brightness",
        "givre": "frost", "3 bruits": "noise", "15 corruptions": "all", "contraste, sévérité 5": "contrast5",
        "brouillard, sévérité 5": "fog5"}


def stats(d, seed):
    e = json.loads((d / f"p0_s{seed}.eval.json").read_text())
    c0 = e["clean"]["linear"]
    r = {c: 100 * (np.array([e["corrupted"][c][str(s)]["linear"] for s in range(1, 6)]) - CHANCE) / (c0 - CHANCE)
         for c in SEEN}
    return {"clean": 100 * c0, "contrast": r["contrast"].mean(), "fog": r["fog"].mean(),
            "brightness": r["brightness"].mean(), "frost": r["frost"].mean(),
            "noise": np.mean([r[c].mean() for c in SEEN[:3]]), "all": np.mean([r[c].mean() for c in SEEN]),
            "contrast5": r["contrast"][4], "fog5": r["fog"][4]}


res = {m: [stats(d, s) for s in (0, 1)] for m, d in MODELS.items()}
print("| rétention (%) | " + " | ".join(MODELS) + " |")
print("|---" * (len(MODELS) + 1) + "|")
for label, key in ROWS.items():
    cells = [f"{(a[key] + b[key]) / 2:.1f} ({a[key]:.1f} · {b[key]:.1f})" for a, b in res.values()]
    print(f"| {label} | " + " | ".join(cells).replace(".", ",") + " |")
