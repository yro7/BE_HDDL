"""Augmentations de LeJEPA, calculées en batch sur GPU.

Même recette que l'exemple minimal officiel (MINIMAL.md du dépôt rbalestr-lab/lejepa) :
RandomResizedCrop(scale 0.08-1), ColorJitter(0.8, 0.8, 0.8, 0.2) p=0.8, niveaux de gris p=0.2,
flou gaussien p=0.5, solarisation p=0.2, flip horizontal, normalisation ImageNet.

Différences avec torchvision, assumées :
- l'ordre du color jitter est fixe (luminosité, contraste, saturation, teinte) au lieu d'être tiré au hasard
- la teinte est tournée dans l'espace YIQ (approximation de la rotation HSV)
- le flou est mis à l'échelle de la résolution (noyau 7 et sigma 0.1-2 à 128 px)
"""

import math

import torch
import torch.nn.functional as F

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

_RGB2YIQ = torch.tensor([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]])
_YIQ2RGB = torch.linalg.inv(_RGB2YIQ)


def normalize(x):
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def to_eval(x_uint8, size):
    """Prétraitement de test : redimensionnement (les images stockées sont déjà carrées) puis normalisation."""
    x = x_uint8.float() / 255
    if x.shape[-1] != size:
        x = F.interpolate(x, size=(size, size), mode="bilinear", antialias=True, align_corners=False)
    return normalize(x)


def _gray(x):
    return (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])


def _u(n, lo, hi, device):
    return torch.empty(n, device=device).uniform_(lo, hi)


class GPUAugment:
    def __init__(self, size, scale=(0.08, 1.0), ratio=(3 / 4, 4 / 3), jitter=(0.8, 0.8, 0.8, 0.2),
                 p_jitter=0.8, p_gray=0.2, p_blur=0.5, p_solarize=0.2):
        self.size, self.scale, self.ratio = size, scale, ratio
        self.jitter, self.p_jitter, self.p_gray = jitter, p_jitter, p_gray
        self.p_blur, self.p_solarize = p_blur, p_solarize
        self.blur_k = max(3, 2 * int(3 * size / 128) + 1)
        self.blur_sigma = (0.1 * size / 128, 2.0 * size / 128)

    def crop_flip(self, x):
        B, dev = x.shape[0], x.device
        area = _u(B, *self.scale, dev)
        logr = _u(B, math.log(self.ratio[0]), math.log(self.ratio[1]), dev)
        w = (area * logr.exp()).sqrt().clamp(max=1.0)
        h = (area / logr.exp()).sqrt().clamp(max=1.0)
        cx = _u(B, -1, 1, dev) * (1 - w)
        cy = _u(B, -1, 1, dev) * (1 - h)
        flip = torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0)
        theta = torch.zeros(B, 2, 3, device=dev)
        theta[:, 0, 0], theta[:, 0, 2] = w * flip, cx
        theta[:, 1, 1], theta[:, 1, 2] = h, cy
        grid = F.affine_grid(theta, (B, 3, self.size, self.size), align_corners=False)
        return F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)

    def color(self, x):
        B, dev = x.shape[0], x.device
        b, c, s, hue = self.jitter
        y = x * _u(B, 1 - b, 1 + b, dev).view(B, 1, 1, 1)
        y = y.clamp(0, 1)
        m = _gray(y).mean((2, 3), keepdim=True)
        y = ((y - m) * _u(B, 1 - c, 1 + c, dev).view(B, 1, 1, 1) + m).clamp(0, 1)
        g = _gray(y)
        y = ((y - g) * _u(B, 1 - s, 1 + s, dev).view(B, 1, 1, 1) + g).clamp(0, 1)
        a = _u(B, -hue, hue, dev) * 2 * math.pi
        rot = torch.zeros(B, 3, 3, device=dev)
        rot[:, 0, 0] = 1
        rot[:, 1, 1], rot[:, 1, 2], rot[:, 2, 1], rot[:, 2, 2] = a.cos(), -a.sin(), a.sin(), a.cos()
        M = _YIQ2RGB.to(dev) @ rot @ _RGB2YIQ.to(dev)
        y = torch.einsum("bij,bjhw->bihw", M, y).clamp(0, 1)
        keep = torch.rand(B, 1, 1, 1, device=dev) < self.p_jitter
        return torch.where(keep, y, x)

    def blur(self, x):
        B, C, H, W = x.shape
        dev, k = x.device, self.blur_k
        sigma = _u(B, *self.blur_sigma, dev).view(B, 1)
        r = torch.arange(k, device=dev, dtype=x.dtype) - k // 2
        g = torch.exp(-r.view(1, k) ** 2 / (2 * sigma**2))
        g = (g / g.sum(1, keepdim=True)).repeat_interleave(C, 0)  # (B*C, k)
        y = x.reshape(1, B * C, H, W)
        y = F.conv2d(F.pad(y, (k // 2, k // 2, 0, 0), mode="reflect"), g.view(B * C, 1, 1, k), groups=B * C)
        y = F.conv2d(F.pad(y, (0, 0, k // 2, k // 2), mode="reflect"), g.view(B * C, 1, k, 1), groups=B * C)
        keep = torch.rand(B, 1, 1, 1, device=dev) < self.p_blur
        return torch.where(keep, y.view(B, C, H, W), x)

    @torch.no_grad()
    def __call__(self, x_uint8):
        """(B, 3, H, W) uint8 sur GPU -> (B, 3, size, size) float normalisé."""
        x = self.crop_flip(x_uint8.float() / 255)
        x = self.color(x)
        B, dev = x.shape[0], x.device
        x = torch.where(torch.rand(B, 1, 1, 1, device=dev) < self.p_gray, _gray(x).expand_as(x), x)
        x = self.blur(x)
        sol = torch.rand(B, 1, 1, 1, device=dev) < self.p_solarize
        x = torch.where(sol & (x >= 0.5), 1 - x, x)
        return normalize(x)

    def views(self, x_uint8, V):
        """(B, 3, H, W) uint8 -> (B, V, 3, size, size)."""
        return torch.stack([self(x_uint8) for _ in range(V)], dim=1)
