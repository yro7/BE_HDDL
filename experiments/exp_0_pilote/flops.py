"""FLOPs par vue (forward + backward) et débit bf16 atteignable sur la carte.

Sert à estimer la fraction du GPU qu'on utilise vraiment (débit mesuré par le bench / débit max).
Usage : bash scripts/py.sh experiments/exp_0_pilote/flops.py
"""

import os
import sys
import time

import torch
from torch.utils.flop_counter import FlopCounterMode

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
from models import Encoder  # noqa: E402


def flops_par_vue(arch, patch, res=128, n=8):
    net = Encoder(arch, res, patch).cuda()
    x = torch.randn(n, 1, 3, res, res, device="cuda")
    with FlopCounterMode(display=False) as fc:
        _, _, proj = net(x)
        proj.sum().backward()
    return fc.get_total_flops() / n


def matmul_tflops(n=8192, iters=50):
    a = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
    for _ in range(5):
        a @ b
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(iters):
        a @ b
    torch.cuda.synchronize()
    return 2 * n**3 * iters / (time.time() - t0) / 1e12


if __name__ == "__main__":
    print(f"matmul bf16 {matmul_tflops():.0f} TFLOPS")
    for arch, patch in [("resnet18", None), ("resnet50", None), ("vit_small", 16), ("vit_small", 8)]:
        print(f"{arch}{patch or ''} {flops_par_vue(arch, patch) / 1e9:.2f} GFLOPs par vue (fwd+bwd)")
