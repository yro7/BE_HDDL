"""MAE in the kit: same data, corruptions, evaluation and run files as LeJEPA and I-JEPA, only the model and its loss change.

Model: the official code (_mae/, Meta). An encoder sees 25 % of the patches, a decoder rebuilds the pixels of the masked
ones; loss = mean squared error on the masked patches, on per-patch normalized pixels (norm_pix_loss, the recipe of
the paper's best results). Augmentation: the official one, a random resized crop (scale 0.2-1) and a horizontal flip.
Contract of models.py: features(x) -> (feat, emb), feat = mean of the encoder patch tokens on the whole image
(the same read-out as our I-JEPA, so the two are compared on the same footing), emb = feat.

target = "latent" is our control, not the paper (the mirror of I-JEPA's target = "pixels"): the decoder regresses
I-JEPA's target instead of the pixels, i.e. the patch tokens of an EMA copy of the encoder on the whole image, after
LayerNorm (EMA schedule of I-JEPA, 0.996 -> 1). Only the last linear layer of the decoder changes (to the encoder
width); masking, crop, decoder, schedules, the mean squared error on the masked patches and the evaluated encoder
(the online one) stay those of MAE.

Recipe: epochs and batch of the LeJEPA pilot (200, 256), for the comparison. The rest is the official config:
base lr 1.5e-4 scaled linearly with the batch (lr = blr * bs / 256), AdamW betas (0.9, 0.95), weight decay 0.05,
cosine schedule per step down to 0, warmup 40 of 800 epochs (same fraction: 10 of 200), decoder 8 blocks of width 512.
Differences with the official loop: bfloat16 instead of fp16 with a loss scaler, no distributed training.
"""

import copy
import json
import math
import time
from dataclasses import asdict, dataclass
from functools import partial

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import models, runs
from ._mae.models_mae import MaskedAutoencoderViT
from .augment import GPUAugment
from .ijepa import ema_at, snapshot
from .pretrain import online_acc

SIZES = {"vit_tiny": (192, 12, 3), "vit_small": (384, 12, 6), "vit_base": (768, 12, 12)}  # width, depth, heads
ENCODER = ("cls_token", "pos_embed", "patch_embed", "blocks", "norm")  # the encoder parts of MaskedAutoencoderViT


@dataclass
class Config:
    method: str = "mae"
    dataset: str = "imagenette"
    arch: str = "vit_small"
    patch: int = 8
    res: int = 128
    epochs: int = 200
    bs: int = 256
    crop_scale: tuple = (0.2, 1.0)
    blr: float = 1.5e-4  # lr = blr * bs / 256
    min_lr: float = 0.0
    warmup: int = 10
    wd: float = 0.05
    betas: tuple = (0.9, 0.95)
    mask_ratio: float = 0.75
    norm_pix_loss: bool = True
    dec_dim: int = 512
    dec_depth: int = 8
    dec_heads: int = 16
    target: str = "pixels"  # "pixels" (MAE) or "latent" (the control)
    ema: tuple = (0.996, 1.0)  # momentum of the target encoder, latent target only
    seed: int = 0
    eval_every: int = 10  # online probe and latent snapshot every n epochs
    save_epochs: tuple = (25, 50, 100)


def encode(m, x):
    """The whole image through the encoder of m (the MAE or its EMA copy), no masking -> the patch tokens."""
    x = m.patch_embed(x) + m.pos_embed[:, 1:]
    cls = (m.cls_token + m.pos_embed[:, :1]).expand(len(x), -1, -1)
    x = torch.cat((cls, x), dim=1)
    for blk in m.blocks:
        x = blk(x)
    return m.norm(x)[:, 1:]


class MAE(nn.Module):
    def __init__(self, arch, res, patch, dec_dim, dec_depth, dec_heads, norm_pix_loss, target="pixels"):
        super().__init__()
        assert target in ("pixels", "latent"), target
        dim, depth, heads = SIZES[arch]
        self.mae = MaskedAutoencoderViT(img_size=res, patch_size=patch, embed_dim=dim, depth=depth, num_heads=heads,
                                        decoder_embed_dim=dec_dim, decoder_depth=dec_depth,
                                        decoder_num_heads=dec_heads, mlp_ratio=4,
                                        norm_layer=partial(nn.LayerNorm, eps=1e-6), norm_pix_loss=norm_pix_loss)
        self.feat_dim, self.latent = dim, target == "latent"
        if self.latent:  # after the official init: same seed, same starting encoder and decoder as MAE
            self.mae.decoder_pred = nn.Linear(dec_dim, dim)
            self.mae._init_weights(self.mae.decoder_pred)
            self.target = nn.Module()  # the EMA copy of the encoder, decoder left out
            for k in ENCODER:
                setattr(self.target, k, copy.deepcopy(getattr(self.mae, k)))
            self.target.requires_grad_(False)

    def features(self, x):
        """The whole image through the encoder, no masking."""
        feat = encode(self.mae, x).mean(1)
        return feat, feat

    def loss(self, x, mask_ratio):
        """-> (MAE loss, features of the full images, for the online probe)."""
        if self.latent:
            loss = self.latent_loss(x, mask_ratio)
        else:
            loss, _, _ = self.mae(x, mask_ratio)
        with torch.no_grad():
            feat = self.features(x)[0]
        return loss, feat

    def latent_loss(self, x, mask_ratio):
        """The official forward with I-JEPA's target in place of the normalized pixels."""
        with torch.no_grad():
            h = encode(self.target, x)
            h = F.layer_norm(h, (h.size(-1),))
        latent, mask, ids_restore = self.mae.forward_encoder(x, mask_ratio)
        pred = self.mae.forward_decoder(latent, ids_restore)
        loss = ((pred - h) ** 2).mean(dim=-1)  # as the official forward_loss
        return (loss * mask).sum() / mask.sum()

    @torch.no_grad()
    def update_target(self, m):
        online = dict(self.mae.named_parameters())
        pairs = [(p, online[n]) for n, p in self.target.named_parameters() if online[n].requires_grad]
        tp = [p for p, _ in pairs]
        torch._foreach_mul_(tp, m)
        torch._foreach_add_(tp, [q for _, q in pairs], alpha=1 - m)


def build(cfg):
    """cfg: a Config or the dict of a checkpoint."""
    c = asdict(cfg) if not isinstance(cfg, dict) else cfg
    return MAE(c["arch"], c["res"], c["patch"], c["dec_dim"], c["dec_depth"], c["dec_heads"], c["norm_pix_loss"],
               c.get("target", "pixels"))


def count_encoder(net):
    """Parameters of what is evaluated: everything but the decoder (and the EMA copy, latent target)."""
    return sum(p.numel() for n, p in net.named_parameters()
               if not n.startswith(("mae.decoder", "mae.mask_token", "target.")))


def lr_at(epoch, warmup, epochs, lr, min_lr):
    """Official util/lr_sched.py: epoch is fractional (step / steps per epoch), warmup then half cosine."""
    if epoch < warmup:
        return lr * epoch / warmup
    return min_lr + (lr - min_lr) * 0.5 * (1. + math.cos(math.pi * (epoch - warmup) / (epochs - warmup)))


def param_groups(net, wd):
    """Official add_weight_decay: no weight decay on biases and 1-d parameters; frozen ones (pos_embed) left out."""
    decay, no_decay = [], []
    for n, p in net.named_parameters():
        if p.requires_grad:
            (no_decay if p.ndim == 1 or n.endswith(".bias") else decay).append(p)
    return [{"params": no_decay, "weight_decay": 0.0}, {"params": decay, "weight_decay": wd}]


def pretrain(cfg, ds, run, extra=None):
    """Same contract as pretrain.pretrain: per-epoch log, checkpoints, train.json last (marks the run as done)."""
    if run.train_json.exists():
        print(f"{run.name}: training already done", flush=True)
        return
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.reset_peak_memory_stats()
    git = runs.git_state()

    x, y = ds["train_x"], ds["train_y"]
    N, steps = len(x), len(x) // cfg.bs
    total = steps * cfg.epochs
    lr_ref = cfg.blr * cfg.bs / 256
    aug = GPUAugment(cfg.res, scale=cfg.crop_scale, p_jitter=0, p_gray=0, p_blur=0, p_solarize=0)  # crop and flip
    net = build(cfg).cuda()
    probe = nn.Sequential(nn.LayerNorm(net.feat_dim), nn.Linear(net.feat_dim, ds["num_classes"])).cuda()
    opt = torch.optim.AdamW(param_groups(net, cfg.wd) + [
        {"params": probe.parameters(), "lr": 1e-3, "weight_decay": 1e-7, "probe": True}], lr=lr_ref, betas=cfg.betas)
    gen = torch.Generator(device="cuda").manual_seed(cfg.seed)
    snapshot(net, ds["test_x"], cfg.res, run.dir / "latent" / "e0.pt")  # the untrained encoder

    run.log.parent.mkdir(parents=True, exist_ok=True)
    t0, step, diverged = time.time(), 0, False
    with open(run.log, "w") as log:
        for epoch in range(1, cfg.epochs + 1):
            perm = torch.randperm(N, device="cuda", generator=gen)
            acc = torch.zeros(2, device="cuda")
            net.train(), probe.train()
            for i in range(steps):
                j = perm[i * cfg.bs:(i + 1) * cfg.bs]
                lr = lr_at(step / steps, cfg.warmup, cfg.epochs, lr_ref, cfg.min_lr)
                for g in opt.param_groups:
                    if not g.get("probe"):
                        g["lr"] = lr
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, feat = net.loss(aug(x[j]), cfg.mask_ratio)
                    probe_loss = F.cross_entropy(probe(feat), y[j])
                opt.zero_grad(set_to_none=True)
                (loss + probe_loss).backward()
                opt.step()
                if net.latent:
                    net.update_target(ema_at(step, total, *cfg.ema))
                acc += torch.stack([loss.float(), probe_loss.float()]).detach()
                step += 1
            rec = {"epoch": epoch, "time_min": round((time.time() - t0) / 60, 2), "lr": lr}
            rec |= {k: round(v / steps, 5) for k, v in zip(("loss", "probe"), acc.tolist())}
            diverged = not math.isfinite(rec["loss"])
            if diverged:
                rec["diverged"] = True
            elif epoch % cfg.eval_every == 0 or epoch == cfg.epochs:
                rec["online_acc"] = round(online_acc(net, probe, ds["test_x"], ds["test_y"], cfg.res), 4)
                snapshot(net, ds["test_x"], cfg.res, run.dir / "latent" / f"e{epoch}.pt")
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
            if diverged:
                break
            if epoch in cfg.save_epochs and epoch < cfg.epochs:
                models.save(net, cfg, run.ckpt_at(epoch))
    train_min = (time.time() - t0) / 60

    if not diverged:
        models.save(net, cfg, run.ckpt)
    runs.write_json(run.train_json, {
        "config": asdict(cfg) | (extra or {}), "git": git, "gpu": torch.cuda.get_device_name(0),
        "params_backbone": count_encoder(net), "params_total": models.count_params(net),
        "n_train": N, "train_min": round(train_min, 2), "epochs_done": rec["epoch"], "diverged": diverged,
        "peak_mem_GB": round(torch.cuda.max_memory_allocated() / 1e9, 2), "final": rec,
    })
