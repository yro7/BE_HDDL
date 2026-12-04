"""Precomputes everything the demo page shows: the images and what the 6 models answer.

To run on a machine that has the checkpoints and Imagenette (GPU), from the root of the repo:
  bash scripts/py.sh demo/export.py
  bash scripts/py.sh demo/export.py --ckpt lejepa_bruit=/path/model.pt   # a checkpoint that moved

- images: the first test image of each class, clean and under the 19 corruptions x 5 severities.
  Same function and seed as corrupt.test_set: exactly the images of the corrupted test set.
- predictions: for each model found (seed 0), the linear probe fitted as in evaluate (clean train features,
  same recipe, seed 0), then its answer on these 960 images. Its accuracy on the clean test is checked
  against the eval JSON. A model that is not found is skipped: LeJEPA lives on one machine, I-JEPA and MAE
  on another, run the script on both and upload both outputs.

The test split is not stored in the same order on every machine. Once the Space holds images, the other machines
answer on those: download the Space and pass --images (publish.sh does it).

Output in demo/site/ (not in git, uploaded to the Space):
  gallery.json, images/<g>/clean.png, images/<g>/<corruption>_<severity>.png, predictions/<method>_<train>.json
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ssl_kit import corrupt, data, runs  # noqa: E402
from ssl_kit.features import FeatureCache  # noqa: E402
from ssl_kit.metrics import probes  # noqa: E402

SITE = ROOT / "demo" / "site"
DATASET = "imagenette"
EXP = {"lejepa": "exp_1_lejepa_corrupted_train", "ijepa": "exp_3_ijepa_corrupted_train",
       "mae": "exp_4_mae_corrupted_train"}
TRAIN = {"propre": "p0_s0", "bruit": "gaussian_noise_sev5_p1_s0"}  # clean train, and p = 1 gaussian noise sev 5
CONDITIONS = ["clean"] + [f"{c}_{s}" for c in corrupt.SEEN + corrupt.UNSEEN for s in range(1, 6)]


def make_images():
    """-> uint8 (10 * 96, 3, H, W), in the order gallery x CONDITIONS. Also writes the PNGs."""
    x = np.load(data.DATA / DATASET / "test_x.npy", mmap_mode="r")
    y = np.load(data.DATA / DATASET / "test_y.npy")
    gallery, out = [], []
    for g in range(int(y.max()) + 1):
        i = int(np.flatnonzero(y == g)[0])  # first test image of class g
        gallery.append({"label": g, "test_index": i})
        (SITE / "images" / str(g)).mkdir(parents=True, exist_ok=True)
        for cond in CONDITIONS:
            if cond == "clean":
                img = np.array(x[i])
            else:
                c, s = cond.rsplit("_", 1)
                img = corrupt.one(np.array(x[i]), c, int(s), corrupt.TEST_SEED, i, "test")
            Image.fromarray(img).save(SITE / "images" / str(g) / f"{cond}.png")
            out.append(img)
        print(f"images de la classe {g} ok", flush=True)
    runs.write_json(SITE / "gallery.json", gallery)
    return torch.from_numpy(np.stack(out)).permute(0, 3, 1, 2).contiguous()


def load_images(site):
    """-> uint8 (10 * 96, 3, H, W) from an existing site (gallery.json + images/), in the order gallery x CONDITIONS.

    The test split is not stored in the same order on every machine: a machine that answers on images made
    elsewhere must read them, not remake them, so that every model answers on the same photos.
    """
    gallery = runs.read_json(site / "gallery.json")
    out = [np.array(Image.open(site / "images" / str(g) / f"{cond}.png").convert("RGB"))
           for g in range(len(gallery)) for cond in CONDITIONS]
    return torch.from_numpy(np.stack(out)).permute(0, 3, 1, 2).contiguous()


def export_model(key, ckpt, imgs, n_gallery):
    method, train = key.split("_")
    ev = runs.read_json(ROOT / "experiments" / EXP[method] / "results" / "runs" / f"{TRAIN[train]}.eval.json")
    ckpt = Path(ckpt or ev["checkpoint"])
    if not ckpt.exists():
        print(f"{key}: {ckpt} introuvable, sauté")
        return
    feats = FeatureCache(ckpt)
    y = {s: torch.from_numpy(np.load(data.DATA / DATASET / f"{s}_y.npy")).long().cuda() for s in ("train", "test")}
    probe = probes.fit_linear(feats(DATASET, "train"), y["train"])
    acc = probes.accuracy(probe, feats(DATASET, "test"), y["test"])
    print(f"{key}: sonde linéaire {acc:.3f} sur le test propre (JSON : {ev['clean']['linear']:.3f})")

    with torch.no_grad():
        p = probe(feats.extract(imgs).float()).softmax(1).cpu()
    conf, k = p.max(1)
    pred = {}
    for g in range(n_gallery):
        rows = range(g * len(CONDITIONS), (g + 1) * len(CONDITIONS))
        pred[str(g)] = {cond: [int(k[r]), round(float(conf[r]), 3)] for cond, r in zip(CONDITIONS, rows)}
    runs.write_json(SITE / "predictions" / f"{key}.json", pred)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="*", default=[], help="key=path, key in lejepa_propre, ijepa_bruit...")
    ap.add_argument("--images", help="a site folder already holding gallery.json and images/ (the Space's): answer on those")
    a = ap.parse_args()
    paths = dict(s.split("=", 1) for s in a.ckpt)
    imgs = load_images(Path(a.images)) if a.images else make_images()
    for method in EXP:
        for train in TRAIN:
            export_model(f"{method}_{train}", paths.get(f"{method}_{train}"), imgs, len(imgs) // len(CONDITIONS))
