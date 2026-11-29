"""Évalue un modèle entraîné : kNN et sonde linéaire sur le test propre, et sur CIFAR-10-C si le dossier est fourni.

La sonde est entraînée une fois sur le train propre (features de l'encodeur gelé), puis appliquée à tous les jeux de test.
Usage : bash scripts/py.sh scripts/eval_ckpt.py <run> [--encoder target|context] [--cifar10c DIR]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from ijepa_kit import data as D
from ijepa_kit.features import extract_features
from ijepa_kit.metrics.geometry import rankme
from ijepa_kit.metrics.probes import LINEAR_RECIPE, LinearProbe, knn_accuracy
from ijepa_kit.models import build_encoder_predictor
from ijepa_kit.runs import git_state, results_dir, run_dir, write_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--encoder", default="target", choices=["target", "context"])
    ap.add_argument("--cifar10c", help="dossier contenant les .npy de CIFAR-10-C")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--t", type=float, default=0.07)
    args = ap.parse_args()

    ck = torch.load(run_dir(args.run) / "encoder_final.pt", map_location="cpu")
    cfg = ck["config"]
    enc, _ = build_encoder_predictor(cfg["model"]["name"], cfg["mask"]["patch_size"], cfg["data"]["crop_size"],
                                     cfg["model"]["pred_depth"], cfg["model"]["pred_emb_dim"])
    enc.load_state_dict(ck["target_encoder" if args.encoder == "target" else "encoder"])
    enc.cuda().eval()

    d = D.load_cifar10()
    ytr = torch.from_numpy(d["y_train"]).long().cuda()
    yte = torch.from_numpy(d["y_test"]).long().cuda()
    ftr = extract_features(enc, d["x_train"]).cuda()
    fte = extract_features(enc, d["x_test"]).cuda()
    probe = LinearProbe().fit(ftr, ytr)

    def score(feat, y):
        return {"knn": knn_accuracy(ftr, ytr, feat, y, k=args.k, t=args.t), "linear": probe.accuracy(feat, y)}

    out = {"run": args.run, "encoder": args.encoder, "git": git_state(), "knn": {"k": args.k, "t": args.t},
           "linear_recipe": LINEAR_RECIPE, "clean": score(fte, yte), "rankme_train": rankme(ftr)}
    if args.cifar10c:
        cdir = Path(args.cifar10c)
        labels = torch.from_numpy(np.load(cdir / "labels.npy")).long().cuda()
        out["cifar10c"] = {}
        t0 = time.time()
        for f in sorted(cdir.glob("*.npy")):
            if f.name == "labels.npy":
                continue
            x = np.load(f)
            out["cifar10c"][f.stem] = []
            for s in range(5):
                sl = slice(s * 10000, (s + 1) * 10000)
                out["cifar10c"][f.stem].append(score(extract_features(enc, x[sl]).cuda(), labels[sl]))
            print(f.stem, [round(r["linear"], 4) for r in out["cifar10c"][f.stem]], flush=True)
        out["cifar10c_time_s"] = time.time() - t0
    write_json(results_dir(args.run) / f"eval_{args.encoder}.json", out)
    print(json.dumps({"clean": out["clean"], "rankme_train": out["rankme_train"]}))


if __name__ == "__main__":
    main()
