"""Exports what the Hugging Face demo needs: the 6 models with their linear probe, and the gallery images.

To run on a machine that has the checkpoints and Imagenette (GPU), from the root of the repo:
  bash scripts/py.sh demo/export.py                                   # every model it finds
  bash scripts/py.sh demo/export.py --ckpt lejepa_bruit=/path/model.pt  # a checkpoint that moved

Checkpoints are read where the eval JSON says they are (seed 0). A model that is not found is skipped:
LeJEPA lives on one machine, I-JEPA and MAE on another, run the script on both.
The probe is fitted exactly as in evaluate (clean train features, same recipe, seed 0), and its accuracy
on the clean test is checked against the eval JSON.

Output: demo/models/<method>_<train>.pt ({"config", "net", "probe"}, not in git, uploaded to the Space)
        demo/images/<k>.png + demo/images/gallery.json (first test image of each class)
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ssl_kit import data, runs  # noqa: E402
from ssl_kit.features import FeatureCache  # noqa: E402
from ssl_kit.metrics import probes  # noqa: E402

OUT = ROOT / "demo"
EXP = {"lejepa": "exp_1_lejepa_corrupted_train", "ijepa": "exp_3_ijepa_corrupted_train",
       "mae": "exp_4_mae_corrupted_train"}
TRAIN = {"propre": "p0_s0", "bruit": "gaussian_noise_sev5_p1_s0"}  # clean train, and p = 1 gaussian noise sev 5


def export_model(key, ckpt):
    method, train = key.split("_")
    ev = runs.read_json(ROOT / "experiments" / EXP[method] / "results" / "runs" / f"{TRAIN[train]}.eval.json")
    ckpt = Path(ckpt or ev["checkpoint"])
    if not ckpt.exists():
        print(f"{key}: {ckpt} introuvable, sauté")
        return
    feats = FeatureCache(ckpt)
    dataset = feats.cfg["dataset"]
    y = {s: torch.from_numpy(np.load(data.DATA / dataset / f"{s}_y.npy")).long().cuda() for s in ("train", "test")}
    probe = probes.fit_linear(feats(dataset, "train"), y["train"])
    acc = probes.accuracy(probe, feats(dataset, "test"), y["test"])
    print(f"{key}: sonde linéaire {acc:.3f} sur le test propre (JSON : {ev['clean']['linear']:.3f})")

    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    ck["probe"] = {k: v.cpu() for k, v in probe.state_dict().items()}
    (OUT / "models").mkdir(exist_ok=True)
    torch.save(ck, OUT / "models" / f"{key}.pt")


def export_gallery(dataset="imagenette"):
    x = np.load(data.DATA / dataset / "test_x.npy", mmap_mode="r")
    y = np.load(data.DATA / dataset / "test_y.npy")
    (OUT / "images").mkdir(exist_ok=True)
    gallery = []
    for k in range(int(y.max()) + 1):
        i = int(np.flatnonzero(y == k)[0])  # first test image of class k
        Image.fromarray(np.array(x[i])).save(OUT / "images" / f"{k}.png")
        gallery.append({"file": f"{k}.png", "test_index": i, "label": k})
    runs.write_json(OUT / "images" / "gallery.json", gallery)
    print(f"galerie : {len(gallery)} images")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="*", default=[], help="key=path, key in lejepa_propre, ijepa_bruit...")
    a = ap.parse_args()
    paths = dict(s.split("=", 1) for s in a.ckpt)
    for method in EXP:
        for train in TRAIN:
            export_model(f"{method}_{train}", paths.get(f"{method}_{train}"))
    export_gallery()
