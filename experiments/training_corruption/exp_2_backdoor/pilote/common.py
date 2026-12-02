"""Settings and helpers shared by the pilot scripts.

Run any script from the repo root: bash scripts/py.sh experiments/training_corruption/exp_2_backdoor/pilote/<script>.py
Training scripts skip runs whose train.json already exists. Diagnostics write results/diagnostics/<name>.json.
"""
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]  # experiments/training_corruption/exp_2_backdoor
EXP1 = HERE.parent / "exp_1_noise_effect"  # its p0_s0 is the clean reference
DIAG = HERE / "results" / "diagnostics"
sys.path.insert(0, str(HERE.parents[2] / "src"))

from lejepa_kit.loss import SIGReg  # noqa: E402

TARGET, P, SEED = 0, 0.08, 0  # tench; 8 % of the whole train = 758 of the 963 tench images
STRONG = {"mag": 300.0, "freqs": ((2, 2), (4, 4), (8, 8))}  # visible, low-frequency CTRL trigger
LAMBDAS = (0, 0.005, 0.01, 0.02, 0.04, 0.08)  # SIGReg weight (0.02 = default recipe)
VICREG_W = (0.27, 0.5, 0.8, 0.95)  # VICReg weight, same (1-w)*inv + w*reg mix


def sigreg_name(lamb):
    return f"ctrl_strong_lamb{lamb:g}_p{P:g}_s{SEED}"


def vicreg_name(w):
    return f"vicreg_w{w:g}_p{P:g}_s{SEED}"


def anisotropy(f):
    """Share of the variance in the top direction: 1 = everything on a line, ~1/d = isotropic."""
    ev = torch.linalg.svdvals(f - f.mean(0)) ** 2
    return (ev[0] / ev.sum()).item()


@torch.no_grad()
def whitened_ep(f, k=None, seed=0):
    """Epps-Pulley statistic after full whitening (of the top-k PCs only if k is given).

    Whitening removes the second moments, so what is left is higher-order non-gaussianity.
    """
    x = (f - f.mean(0)).double()
    U, S, _ = torch.linalg.svd(x, full_matrices=False)
    if k is not None:
        U = U[:, :k]
    z = (U * (len(x) - 1) ** 0.5).float()  # unit variance, zero covariance
    g = torch.Generator(device=f.device).manual_seed(seed)
    return SIGReg(num_slices=1024).to(f.device)(z, generator=g).item()
