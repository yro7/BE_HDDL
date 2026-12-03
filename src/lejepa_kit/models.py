"""Encoder (backbone + projector) and Adapter for models coming from elsewhere.

Common contract: features(x) -> (feat, emb). feat is what we evaluate, emb is what the projector gets.
Anything that follows this contract goes through the evaluation: our Encoder, the official code,
a pretrained timm model, an untrained network (the floor).

- feat: the representation (CLS token for a ViT, average pooling for a ResNet)
- emb: feat through a linear layer to 512 dims (as in the official minimal example)
The projector (MLP 512 -> 2048 -> 2048 -> proj_dim, BatchNorm) takes emb; the LeJEPA loss is on its output.
Adapter: not written yet, not needed for exp 1.
"""

from dataclasses import asdict, is_dataclass
from pathlib import Path

import timm
import torch
import torch.nn as nn
import torchvision
from torchvision.ops import MLP

VIT_SIZES = {"tiny": "vit_tiny_patch16_224", "small": "vit_small_patch16_224", "base": "vit_base_patch16_224"}


def build_backbone(arch, res, patch=None):
    """arch: resnet18, resnet50, vit_tiny, vit_small, vit_base. Returns (module, feat dim)."""
    if arch.startswith("vit_"):
        m = timm.create_model(VIT_SIZES[arch[4:]], pretrained=False, img_size=res, patch_size=patch,
                              num_classes=0, drop_path_rate=0.1)
        return m, m.num_features
    m = getattr(torchvision.models, arch)(weights=None)
    if res <= 64:  # CIFAR stem: 3x3 conv without stride, no maxpool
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


def save(net, cfg, path):
    """net must be the plain module, not the torch.compile wrapper (its state_dict keys get a prefix)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cfg = asdict(cfg) if is_dataclass(cfg) else dict(cfg)
    torch.save({"config": cfg, "net": net.state_dict()}, path)


def load(path, device="cuda"):
    """Returns (net in eval mode, config dict). Also reads the pilot checkpoints, the I-JEPA ones and the MAE ones (same format)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    if cfg.get("method") == "ijepa":
        from . import ijepa
        net = ijepa.build(cfg)
    elif cfg.get("method") == "mae":
        from . import mae
        net = mae.build(cfg)
    else:
        net = Encoder(cfg["arch"], cfg["res"], cfg.get("patch"), proj_dim=cfg.get("proj_dim", 16))
    net.load_state_dict(ckpt["net"])
    return net.to(device).eval(), cfg
