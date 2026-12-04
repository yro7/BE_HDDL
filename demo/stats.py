"""Accuracy of the 6 models on the whole test set (3 925 images), for the demo page. No GPU: reads the eval JSONs.

  python demo/stats.py   ->  demo/site/stats.json  {model: {corruption: [accuracy at severity 0..5]}}, mean of 2 seeds
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = {"lejepa": "exp_1_lejepa_corrupted_train", "ijepa": "exp_3_ijepa_corrupted_train",
       "mae": "exp_4_mae_corrupted_train"}
TRAIN = {"propre": "p0", "bruit": "gaussian_noise_sev5_p1"}

stats = {}
for m, exp in EXP.items():
    for t, run in TRAIN.items():
        evs = [json.loads((ROOT / "experiments" / exp / "results" / "runs" / f"{run}_s{s}.eval.json").read_text())
               for s in (0, 1)]
        stats[f"{m}_{t}"] = {
            c: [round(sum(e["clean"]["linear"] if k == 0 else e["corrupted"][c][str(k)]["linear"] for e in evs) / 2, 4)
                for k in range(6)]
            for c in evs[0]["corrupted"]}
(ROOT / "demo" / "site" / "stats.json").write_text(json.dumps(stats))
print("demo/site/stats.json :", {k: v["gaussian_noise"] for k, v in stats.items()})
