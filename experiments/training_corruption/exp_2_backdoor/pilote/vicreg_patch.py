"""VICReg's anti-collapse term as a drop-in for SIGReg inside lejepa_kit.pretrain.

Same invariance term and same (1-w)*inv + w*reg mix as LeJEPA: only the regularizer changes.
VICReg constrains second moments only (per-dim std >= 1, zero off-diagonal covariance),
where SIGReg pushes the whole projected distribution towards an isotropic gaussian.
"""
import torch
import torch.nn.functional as F

from lejepa_kit import pretrain as _pt

COV_W = 0.04  # VICReg's cov:var ratio (1:25)


def vicreg_reg(proj, gamma=1.0, eps=1e-4, cov_w=COV_W):
    """proj (V, N, K) -> (reg, var, cov), each view regularized on its own batch statistics."""
    with torch.autocast("cuda", enabled=False):
        z = proj.float()
        z = z - z.mean(-2, keepdim=True)
        std = (z.var(-2) + eps).sqrt()  # (V, K)
        var = F.relu(gamma - std).mean()
        N, K = z.shape[-2:]
        cov = z.transpose(-1, -2) @ z / (N - 1)  # (V, K, K)
        off = cov - torch.diag_embed(torch.diagonal(cov, dim1=-2, dim2=-1))
        covl = off.square().sum((-2, -1)).div(K).mean()
    return var + cov_w * covl, var, covl


def vicreg_loss(proj, sigreg, lamb):
    """Same signature as loss.lejepa_loss; sigreg is ignored, lamb is the regularizer weight w."""
    inv = (proj.mean(0) - proj).square().mean()
    reg, _, _ = vicreg_reg(proj)
    return reg * lamb + inv * (1 - lamb), inv, reg


def install():
    """pretrain() looks lejepa_loss up in its module at each step: patching the name swaps the loss."""
    _pt.lejepa_loss = vicreg_loss
