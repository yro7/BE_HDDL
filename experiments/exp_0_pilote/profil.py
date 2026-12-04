"""Répartit le temps GPU d'un profil (train.py --bench --profile) par famille de kernels.

- conv : cuDNN / CUTLASS (implicit gemm), y compris le padding NHWC de cuDNN
- triton : ce que torch.compile a fusionné autour des convs (BatchNorm, ReLU, pooling, leurs backward)
- matmul : couches linéaires (tête, projecteur, sonde)
- aten : kernels PyTorch hors compile, surtout augmentations, loss/SIGReg et optimiseur
Le tableau ne garde que les 60 plus gros kernels, le reste est compté dans "hors top 60".
Usage : bash scripts/py.sh experiments/exp_0_pilote/profil.py
"""

import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(ROOT, "results", "exp_0_pilote", "debit")


def ms(s):
    v = float(re.sub(r"[a-z]+", "", s))
    return v / 1e3 if s.endswith("us") else v * 1e3 if s.endswith("s") and not s.endswith("ms") else v


def famille(name):
    if "triton_" in name:
        return "triton"
    if re.search(r"cudnn|xmma|ImplicitGemmConv|implicit_gemm|nhwc|conv2d_|fprop|dgrad|wgrad", name) and "depthwise" not in name:
        return "conv"
    if "gemm" in name or "Gemm" in name:
        return "matmul"
    return "aten"


for f in sorted(os.listdir(D)):
    if not f.startswith("profil_"):
        continue
    lines = open(os.path.join(D, f)).read().splitlines()
    total = ms(next(l for l in lines if l.startswith("Self CUDA time total")).split(":")[1].strip())
    parts = {}
    for l in lines[3:]:
        if l.startswith("-"):
            break
        cols = l[90:].split()
        parts[famille(l[:90])] = parts.get(famille(l[:90]), 0) + ms(cols[5])
    parts["hors top 60"] = total - sum(parts.values())
    print(f[7:-4], f"{total / 10:.1f} ms GPU par pas :", ", ".join(f"{k} {v / total:.0%}" for k, v in sorted(parts.items(), key=lambda x: -x[1])))
