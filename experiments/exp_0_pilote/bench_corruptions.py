"""Pilote : coût CPU de génération des corruptions (paquet imagecorruptions = code d'ImageNet-C).

Pour chaque résolution, temps moyen par image et par corruption (sévérité 3, 1 cœur),
puis estimation du temps pour corrompre tout le train de chaque dataset sur 8 cœurs.
Sortie : results/exp_0_pilote/bench_corruptions.json
"""

import json
import os
import time
import warnings

import numpy as np
from imagecorruptions import corrupt, get_corruption_names
from PIL import Image

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(os.environ.get("HDDL_SCRATCH", os.path.join(ROOT, ".scratch")), "data")

imgs = np.load(os.path.join(DATA, "imagenette", "train_x.npy"), mmap_mode="r")[::500][:10]
names = get_corruption_names("all")  # 15 du benchmark + 4 de validation
out = {"corruptions": names, "ms_per_image": {}}
for res in (32, 64, 128):
    batch = [np.asarray(Image.fromarray(im).resize((res, res), Image.BICUBIC)) for im in imgs]
    out["ms_per_image"][res] = {}
    for c in names:
        t0 = time.time()
        try:
            for im in batch:
                y = corrupt(im, corruption_name=c, severity=3)
                assert y.shape[:2] == (res, res), y.shape
            out["ms_per_image"][res][c] = round(1000 * (time.time() - t0) / len(batch), 1)
        except Exception as e:  # noqa: BLE001
            out["ms_per_image"][res][c] = f"erreur: {type(e).__name__}: {e}"[:120]
    ok = [v for v in out["ms_per_image"][res].values() if isinstance(v, float)]
    out["ms_per_image"][res]["moyenne"] = round(float(np.mean(ok)), 1)
    print(res, out["ms_per_image"][res], flush=True)

n_train = {"cifar10": (50000, 32), "tinyimagenet": (100000, 64), "imagenette": (9469, 128)}
out["minutes_train_complet_8_coeurs"] = {
    d: round(n * out["ms_per_image"][r]["moyenne"] / 1000 / 60 / 8, 1) for d, (n, r) in n_train.items()}
print(out["minutes_train_complet_8_coeurs"])
with open(os.path.join(ROOT, "results", "exp_0_pilote", "bench_corruptions.json"), "w") as fh:
    json.dump(out, fh, indent=1)
