"""Encoder (backbone + projector) and Adapter for models coming from elsewhere.

Common contract: features(x) -> (feat, emb). feat is what we evaluate, emb is what the projector gets.
Anything that follows this contract goes through the evaluation: our Encoder, the official code,
a pretrained timm model, an untrained network (the floor).

- feat: the representation (CLS token for a ViT, average pooling for a ResNet)
- emb: feat through a linear layer to 512 dims (as in the official minimal example)
The projector (MLP 512 -> 2048 -> 2048 -> proj_dim, BatchNorm) takes emb; the LeJEPA loss is on its output.
Adapter: a public pretrained ViT (timm), evaluated as is; save_pretrained writes a checkpoint that only names it,
so evaluate() and the feature cache run on it as on our own runs.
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


class Adapter(nn.Module):
    """A pretrained ViT from timm behind the common contract, for evaluation only (frozen, never trained here).

    name: the timm model. weights, key: a checkpoint file and the entry to load from it, for the checkpoints timm
    reads differently from their paper (I-JEPA: timm loads the context encoder, the paper and our own runs evaluate
    the EMA one, "target_encoder"). Else timm's own pretrained weights.
    feat = mean of the patch tokens after the last norm, the read-out of our MAE and I-JEPA.
    Inputs: the ImageNet normalization of augment.to_eval, checked against the model's pretrained config.
    """

    def __init__(self, name, weights=None, key=None, pretrained=True):
        super().__init__()
        from . import augment
        self.backbone = timm.create_model(name, pretrained=pretrained and weights is None, num_classes=0)
        if weights is not None:
            from timm.models.vision_transformer import checkpoint_filter_fn
            sd = torch.load(weights, map_location="cpu", mmap=True, weights_only=True)[key]
            sd = {k.removeprefix("module."): v for k, v in sd.items()}
            self.backbone.load_state_dict(checkpoint_filter_fn(sd, self.backbone))
        c = self.backbone.pretrained_cfg
        for ours, theirs in ((augment.MEAN, c["mean"]), (augment.STD, c["std"])):
            assert torch.allclose(ours.flatten(), torch.tensor(theirs)), (name, theirs)
        self.feat_dim = self.backbone.num_features

    def features(self, x):
        tokens = self.backbone.forward_features(x)
        feat = tokens[:, self.backbone.num_prefix_tokens:].mean(1)
        return feat, feat


def save_pretrained(path, name, res, dataset, weights=None, key=None, pretrained=True):
    """A checkpoint that only names a public model (no weights in it): load() rebuilds the Adapter."""
    cfg = {"method": "pretrained", "name": name, "weights": weights and str(weights), "key": key,
           "pretrained": pretrained, "res": res, "dataset": dataset}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": cfg, "net": None}, path)


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def save(net, cfg, path):
    """net must be the plain module, not the torch.compile wrapper (its state_dict keys get a prefix)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cfg = asdict(cfg) if is_dataclass(cfg) else dict(cfg)
    torch.save({"config": cfg, "net": net.state_dict()}, path)


def load(path, device="cuda"):
    """Returns (net in eval mode, config dict). Also reads the pilot checkpoints, the I-JEPA ones and the MAE ones (same
    format), and the ones of save_pretrained (the Adapter is rebuilt from the config)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    if cfg.get("method") == "ijepa":
        from . import ijepa
        net = ijepa.build(cfg)
    elif cfg.get("method") == "mae":
        from . import mae
        net = mae.build(cfg)
    elif cfg.get("method") == "pretrained":
        net = Adapter(cfg["name"], cfg["weights"], cfg["key"], cfg["pretrained"])
        return net.to(device).eval(), cfg
    else:
        net = Encoder(cfg["arch"], cfg["res"], cfg.get("patch"), proj_dim=cfg.get("proj_dim", 16))
    net.load_state_dict(ckpt["net"])
    return net.to(device).eval(), cfg
