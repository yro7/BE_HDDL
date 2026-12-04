"""Backbones + projecteur pour LeJEPA.

Le backbone renvoie deux choses :
- feat : la représentation (token CLS pour un ViT, average pooling pour un ResNet), c'est elle qu'on évalue
- emb  : feat passée dans une couche linéaire vers 512 dims (comme dans l'exemple minimal officiel)
Le projecteur (MLP 512 -> 2048 -> 2048 -> proj_dim, BatchNorm) prend emb ; la loss LeJEPA porte sur sa sortie.
"""

import timm
import torch
import torch.nn as nn
import torchvision
from torchvision.ops import MLP

VIT_SIZES = {"tiny": "vit_tiny_patch16_224", "small": "vit_small_patch16_224", "base": "vit_base_patch16_224"}


def build_backbone(arch, res, patch=None):
    """arch : resnet18, resnet50, vit_tiny, vit_small, vit_base. Renvoie (module, dim de feat)."""
    if arch.startswith("vit_"):
        m = timm.create_model(VIT_SIZES[arch[4:]], pretrained=False, img_size=res, patch_size=patch,
                              num_classes=0, drop_path_rate=0.1)
        return m, m.num_features
    m = getattr(torchvision.models, arch)(weights=None)
    if res <= 64:  # stem "CIFAR" : conv 3x3 sans stride, pas de maxpool
        m.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        m.maxpool = nn.Identity()
    dim = m.fc.in_features
    m.fc = nn.Identity()
    return m, dim


class Encoder(nn.Module):
    def __init__(self, arch, res, patch=None, emb_dim=512, proj_dim=16):
        super().__init__()
        self.backbone, self.feat_dim = build_backbone(arch, res, patch)
        self.head = nn.Linear(self.feat_dim, emb_dim)
        self.proj = MLP(emb_dim, [2048, 2048, proj_dim], norm_layer=nn.BatchNorm1d)

    def features(self, x):
        feat = self.backbone(x)
        return feat, self.head(feat)

    def forward(self, views):
        """views (N, V, 3, H, W) -> feat (N*V, F), emb (N*V, 512), proj (V, N, K)."""
        N, V = views.shape[:2]
        feat, emb = self.features(views.flatten(0, 1))
        proj = self.proj(emb).reshape(N, V, -1).transpose(0, 1)
        return feat, emb, proj


def count_params(m):
    return sum(p.numel() for p in m.parameters())
