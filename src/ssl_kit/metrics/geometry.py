"""Structure of the latent space.

- RankMe: effective rank, to spot a collapse
- SIGReg statistic on feat (the loss only constrains the n-dim projection)
- invariance: cos(f(x), f(c(x))) between a clean image and its corrupted version; centred, it compares across backbones
- retrieval top-1 and nearest class centre: does the corrupted image stay next to its clean version, in its class?
- linear CKA: how much the representation moves as severity goes up
- silhouette, in feature space and never in the t-SNE plane

All take features (N, F) on GPU and return a float. Pairs (f, g) are the same images, row by row.
Spectra, covariances and CKA are computed in float64.
"""

import math

import torch
import torch.nn.functional as F

from ..loss import SIGReg


@torch.no_grad()
def rankme(f, eps=1e-7):
    """Effective rank (Garrido et al. 2023): exp of the entropy of the normalized singular values.

    Not centered, as in the pilot. Singular values from the F x F Gram in float64:
    same value as svdvals (to 1e-6), 20x faster on GPU.
    """
    x = f.double()
    s = torch.linalg.eigvalsh(x.T @ x).clamp(min=0).sqrt()
    p = s / s.sum() + eps
    return math.exp(-(p * p.log()).sum().item())


@torch.no_grad()
def participation_ratio(f):
    """(tr S)^2 / tr(S^2), S the covariance: = dim only if isotropic, 1 if a single direction.

    Plug-in estimate, biased down at finite N (about dim / (1 + dim / N) for isotropic data): compare at equal N.
    """
    x = f.double() - f.double().mean(0)
    S = x.T @ x
    return (S.trace().square() / S.square().sum()).item()


@torch.no_grad()
def sigreg_stat(f, seed=0, slices=1024):
    """SIGReg statistic (loss.SIGReg) of the features, after centering and dividing by one scalar
    so that the mean variance per dimension is 1: the mean and the global scale are removed, the anisotropy is kept.

    The slices come from seed, so the value is comparable across models. It grows with N for non-gaussian data:
    only compare values computed at equal N.
    1024 slices instead of the loss's 256: same expected value, the spread over slice draws goes from ~5% to ~2%.
    """
    x = f - f.mean(0)
    x = x / x.square().mean().sqrt()
    g = torch.Generator(device=f.device).manual_seed(seed)
    return SIGReg(num_slices=slices).to(f.device)(x, generator=g).item()


@torch.no_grad()
def invariance(f, g):
    """Mean cos(f_i, g_i). On raw ResNet feat (non-negative) two unrelated images already have cos > 0."""
    return F.cosine_similarity(f, g, dim=1).mean().item()


@torch.no_grad()
def centred_invariance(f, g, mu, mu_g=None):
    """Mean cos(f_i - mu, g_i - mu_g), mu the clean train mean: the invariance once the direction every embedding
    shares is removed, so two unrelated images sit near 0 on any backbone.

    mu_g = mu by default. mu_g = g.mean(0) also removes a shift common to the whole corrupted set (the cloud moving
    as a block), and keeps what the corruption scrambles image by image.
    """
    return F.cosine_similarity(f - mu, g - (mu if mu_g is None else mu_g), dim=1).mean().item()


@torch.no_grad()
def retrieval_top1(f, g, mu):
    """Share of the corrupted images g_i whose nearest clean image (centred cosine) is their own clean version f_i."""
    a, b = F.normalize(f - mu, dim=1), F.normalize(g - mu, dim=1)
    return ((b @ a.T).argmax(1) == torch.arange(len(f), device=f.device)).float().mean().item()


@torch.no_grad()
def class_centres(f, y, mu):
    """(C, F): per class, the unit mean of the unit centred features."""
    u = F.normalize(f - mu, dim=1)
    return F.normalize(torch.stack([u[y == k].mean(0) for k in range(int(y.max()) + 1)]), dim=1)


@torch.no_grad()
def centre_accuracy(g, y, centres, mu):
    """Share of the rows of g whose nearest class centre (cosine, after removing mu) is their class.

    mu: the clean train mean, or g.mean(0) to first move a corrupted cloud back onto the clean one."""
    return ((F.normalize(g - mu, dim=1) @ centres.T).argmax(1) == y).float().mean().item()


@torch.no_grad()
def cka(f, g):
    """Linear CKA (Kornblith et al. 2019) between paired rows; f and g may have different widths."""
    x = f.double() - f.double().mean(0)
    y = g.double() - g.double().mean(0)
    return ((y.T @ x).square().sum() / ((x.T @ x).norm() * (y.T @ y).norm())).item()


@torch.no_grad()
def silhouette(f, y):
    """Mean silhouette with cosine distance, as sklearn's silhouette_score(metric="cosine").

    The distance sums to each class come from the class sums of the normalized features: O(N F C), no N x N matrix.
    """
    u = F.normalize(f.double(), dim=1)
    onehot = F.one_hot(y).double()  # (N, C)
    n = onehot.sum(0)
    dist = n - u @ (onehot.T @ u).T  # (N, C): sum of 1 - cos to each class (own class: self term is 0)
    own = dist.gather(1, y[:, None]).squeeze(1)
    a = own / (n[y] - 1).clamp(min=1)
    b = (dist / n).masked_fill(onehot.bool() | (n == 0), math.inf).min(1).values
    s = (b - a) / torch.maximum(a, b)
    return torch.where(n[y] > 1, s, 0).mean().item()
