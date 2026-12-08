"""The README table: the 2 x 2 {color jitter, none} x {clean train, frozen contrast at severity 5 on half the train}.

Retention = (corrupted linear-probe accuracy - chance) / (clean accuracy - chance), chance = 10 %, same model,
mean of severities 1 to 5 unless
"sévérité 5", as in color_jitter_and_robustness. cos_n = (cos - floor) / (1 - floor): cosine between the embeddings of a clean test image and of its corrupted version,
rescaled by the cosine of two unrelated images (1: same embedding, 0: as far as an unrelated image).
Each cell: mean of the 2 seeds, then seed 0 and seed 1.
"""
import json
from pathlib import Path

import numpy as np

CHANCE = 0.1  # 10 classes, as ssl_kit.metrics.robustness.retention
HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1] / "experiments"
BASE = EXP / "train_and_evaluate_on_corruptions" / "results" / "runs" / "lejepa"
NOJ = EXP / "color_jitter_and_robustness" / "results" / "runs" / "lejepa_nojitter"
FROZEN = "contrast_sev5_p0.5_s{}"
CELLS = {"jitter, train propre": BASE / "p0_s{}", "jitter, contraste figé": BASE / FROZEN,
         "sans jitter, train propre": NOJ / "p0_s{}", "sans jitter, contraste figé": HERE / "results" / "runs" /
         "lejepa_nojitter" / FROZEN}
ROWS = {"précision propre (%)": "clean", "rétention au contraste (%)": "contrast",
        "rétention au contraste, sévérité 5 (%)": "contrast5", "précision au contraste, sévérité 5 (%)": "acc5",
        "cosinus normalisé, contraste sévérité 5": "cos5", "rétention au brouillard (%)": "fog"}


def stats(pattern, seed):
    e = json.loads(Path(f"{pattern}.eval.json".format(seed)).read_text())
    c0 = e["clean"]["linear"]
    r = {c: 100 * (np.array([e["corrupted"][c][str(s)]["linear"] for s in range(1, 6)]) - CHANCE) / (c0 - CHANCE)
         for c in ("contrast", "fog")}
    floor = e["clean"]["invariance_floor"]
    return {"clean": 100 * c0, "contrast": r["contrast"].mean(), "contrast5": r["contrast"][4],
            "acc5": 100 * e["corrupted"]["contrast"]["5"]["linear"], "fog": r["fog"].mean(),
            "cos5": (e["corrupted"]["contrast"]["5"]["invariance"] - floor) / (1 - floor)}


res = {k: [stats(p, s) for s in (0, 1)] for k, p in CELLS.items()}
print("| | " + " | ".join(CELLS) + " |")
print("|---" * (len(CELLS) + 1) + "|")
for label, key in ROWS.items():
    f = "{:.2f}" if key == "cos5" else "{:.1f}"
    cells = [f"{f.format((a[key] + b[key]) / 2)} ({f.format(a[key])} · {f.format(b[key])})" for a, b in res.values()]
    row = " | ".join(cells).replace("-0.00", "0.00").replace(".", ",").replace("-", "−")
    print(f"| {label} | {row} |")
