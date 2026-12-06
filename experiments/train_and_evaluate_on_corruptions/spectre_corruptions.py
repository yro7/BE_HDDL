"""Frequency content of each of the 19 x 5 test corruptions, for the per-corruption analysis of resultats_mae.ipynb.

On a fixed subset of 512 clean test images and their corrupted versions (the same cached test sets as the evaluation),
at the stored resolution: mean radial frequency of the perturbation, share of its power above 0.25 cycle per pixel,
and its RMS. Writes results/spectre_corruptions.json. CPU only, a few minutes.

  bash scripts/py.sh experiments/train_and_evaluate_on_corruptions/spectre_corruptions.py
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from ssl_kit import corrupt, data  # noqa: E402
from ssl_kit.metrics import spectrum  # noqa: E402

DATASET, N, SEED = "imagenette", 512, 0

if __name__ == "__main__":
    clean = np.load(data.DATA / DATASET / "test_x.npy")
    idx = np.sort(np.random.default_rng(SEED).choice(len(clean), N, replace=False))
    clean = clean[idx].transpose(0, 3, 1, 2)  # stored (N, H, W, 3)
    out = {"dataset": DATASET, "n_images": N, "seed": SEED, "resolution": list(clean.shape[-2:]), "corruptions": {}}
    for c in corrupt.SEEN + corrupt.UNSEEN:
        out["corruptions"][c] = {}
        for s in range(1, 6):
            x = corrupt.test_set(DATASET, c, s)[idx].numpy()
            out["corruptions"][c][str(s)] = {k: round(v, 5) for k, v in spectrum.summary(clean, x).items()}
        print(c, out["corruptions"][c]["3"], flush=True)
    path = HERE / "results" / "spectre_corruptions.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print("written", path)
