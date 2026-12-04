"""LeJEPA loss: invariance between views + SIGReg (Epps-Pulley on random projections).

Taken from the official minimal example (MINIMAL.md, rbalestr-lab/lejepa), nothing changed in substance.
"""

import torch
import torch.nn as nn


class SIGReg(nn.Module):
    """Epps-Pulley test on 256 random projections: distance of the embeddings to an isotropic gaussian."""

    def __init__(self, knots=17, num_slices=256):
        super().__init__()
        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        dt = 3 / (knots - 1)
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.num_slices = num_slices
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, proj, generator=None):
        """proj (..., N, K) -> mean statistic (scalar)."""
        A = torch.randn(proj.size(-1), self.num_slices, device=proj.device, generator=generator)
        A = A.div_(A.norm(p=2, dim=0))
        x_t = (proj.float() @ A).unsqueeze(-1) * self.t
        err = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
        statistic = (err @ self.weights) * proj.size(-2)
        return statistic.mean()


def lejepa_loss(proj, sigreg, lamb):
    """proj (V, N, K). Returns (loss, inv, sigreg)."""
    inv = (proj.mean(0) - proj).square().mean()
    sig = sigreg(proj)
    return sig * lamb + inv * (1 - lamb), inv, sig
