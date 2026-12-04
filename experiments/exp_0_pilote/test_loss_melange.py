"""Recalcule la loss LeJEPA sur le test avec des batchs mélangés.

Pourquoi : le test d'Imagenette est rangé par classe, donc les batchs contigus de test_loss() ne contiennent
qu'1 ou 2 classes et SIGReg y est gonflé (et d'autant plus que le modèle sépare bien les classes).
On garde la même fonction et on lui passe le test permuté une fois pour toutes (seed 0).
La colonne "ordonne" doit retomber sur la valeur du json : c'est le contrôle.
Usage : bash scripts/py.sh experiments/exp_0_pilote/test_loss_melange.py
Sortie : results/exp_0_pilote/test_loss_melange.json
"""

import json
import os
import sys
from types import SimpleNamespace

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
from augment import GPUAugment  # noqa: E402
from lejepa import SIGReg  # noqa: E402
from models import Encoder  # noqa: E402
from train import load, test_loss  # noqa: E402

RUNS = os.path.join(os.environ["HDDL_RUNS"], "exp_0_pilote")
RES = os.path.join(ROOT, "results", "exp_0_pilote")

if __name__ == "__main__":
    out, data = {}, {}
    for name in sorted(os.listdir(RUNS)):
        if name.startswith("officiel_"):  # autre classe de modèle, comparée à part dans l'A/B
            continue
        ck = torch.load(os.path.join(RUNS, name, "model.pt"), map_location="cuda", weights_only=False)
        c = ck["config"]
        if c["dataset"] not in data:
            data = {c["dataset"]: load(c["dataset"])}
        d = data[c["dataset"]]
        net = Encoder(c["arch"], c["res"], c["patch"], proj_dim=c["proj_dim"]).cuda()
        net.load_state_dict(ck["net"])
        a = SimpleNamespace(V=c["V"], lamb=c["lamb"])
        perm = torch.randperm(len(d["test_x"]), generator=torch.Generator().manual_seed(0)).cuda()
        melange = dict(d, test_x=d["test_x"][perm], test_y=d["test_y"][perm])
        o = test_loss(net, SIGReg().cuda(), GPUAugment(c["res"]), d, a)
        m = test_loss(net, SIGReg().cuda(), GPUAugment(c["res"]), melange, a)
        old = json.load(open(os.path.join(RES, name + ".json")))["metrics"]["test_lejepa"]
        out[name] = {"json": old, "ordonne": o["test_lejepa"]} | {k + "_melange": v for k, v in m.items()}
        print(name, {k: round(v, 4) for k, v in out[name].items()}, flush=True)
        del net, ck
        torch.cuda.empty_cache()
    with open(os.path.join(RES, "test_loss_melange.json"), "w") as fh:
        json.dump(out, fh, indent=1)
