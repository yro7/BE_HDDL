"""Plancher : les mêmes backbones sans aucun entraînement, évalués comme les runs (full_eval).

Sert à lire les accuracies du pilote : ce qu'un réseau aléatoire donne déjà, LeJEPA n'y est pour rien.
Usage : bash scripts/py.sh experiments/exp_0_pilote/plancher.py
Sortie : results/exp_0_pilote/plancher.json
"""

import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
from evaluate import full_eval  # noqa: E402
from models import Encoder  # noqa: E402
from train import load  # noqa: E402

CONFIGS = [  # (dataset, arch, res, patch)
    ("imagenette", "resnet18", 128, None),
    ("imagenette", "resnet50", 128, None),
    ("imagenette", "vit_small", 128, 16),
    ("imagenette", "vit_small", 128, 8),
    ("cifar10", "resnet18", 32, None),
    ("cifar10", "vit_small", 32, 4),
]

if __name__ == "__main__":
    out, data = {}, {}
    for dataset, arch, res, patch in CONFIGS:
        if dataset not in data:
            data = {dataset: load(dataset)}
        torch.manual_seed(0)
        net = Encoder(arch, res, patch).cuda()
        name = f"{dataset}_{arch}{patch or ''}_r{res}"
        out[name] = full_eval(net, data[dataset], res)
        print(name, {k: round(v, 4) for k, v in out[name].items()}, flush=True)
        del net
        torch.cuda.empty_cache()
    with open(os.path.join(ROOT, "results", "exp_0_pilote", "plancher.json"), "w") as fh:
        json.dump(out, fh, indent=1)
