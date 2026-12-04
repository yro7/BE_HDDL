"""I-JEPA in the kit: same data, corruptions, evaluation and run files as LeJEPA, only the model and its loss change.

Model and masks: the official code (_ijepa/, Meta). The context encoder and the predictor are trained, the target
encoder is an EMA of the context encoder. Loss: smooth L1 between the predicted target blocks and the target-encoder
tokens after LayerNorm. Augmentation: the official one, a random resized crop (scale 0.3-1) and nothing else.
Contract of models.py: features(x) -> (feat, emb), feat = mean of the target-encoder patch tokens (paper, A.1), emb = feat.

target = "pixels" is our control, not the paper: the predictor regresses the pixels of the target blocks instead of
the target-encoder tokens, with the same normalization (LayerNorm over each patch, i.e. MAE's norm_pix_loss) and the
same smooth L1. Only the last linear layer of the predictor changes (to patch * patch * 3 outputs). Everything else
stays: masks, crop, schedules, and the EMA encoder, which no longer gives the targets but is still what is evaluated.

Recipe: epochs and batch of the LeJEPA pilot (200, 256), for the comparison. The rest is the official ImageNet config:
ViT-S/8 at 128 px gives the 16x16 grid of ImageNet 224 px / patch 14, so the official mask scales apply as is;
lr scaled linearly with the batch (1e-3 at 2048); warmup 40 of 300 epochs, same fraction; predictor 6 layers.
"""

import copy
import json
import math
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import models, runs
from ._ijepa import vision_transformer as vit
from ._ijepa.multiblock import MaskCollator
from ._ijepa.tensors import apply_masks, repeat_interleave_batch, trunc_normal_
from .augment import GPUAugment, to_eval
from .pretrain import online_acc


@dataclass
class Config:
    method: str = "ijepa"
    dataset: str = "imagenette"
    arch: str = "vit_small"
    patch: int = 8
    res: int = 128
    epochs: int = 200
    bs: int = 256
    crop_scale: tuple = (0.3, 1.0)
    start_lr: float = 2.5e-5
    lr: float = 1.25e-4
    final_lr: float = 1e-6
    warmup: int = 27
    wd: float = 0.04
    final_wd: float = 0.4
    ema: tuple = (0.996, 1.0)
    pred_depth: int = 6
    pred_dim: int = 384
    enc_mask_scale: tuple = (0.85, 1.0)
    pred_mask_scale: tuple = (0.15, 0.2)
    aspect_ratio: tuple = (0.75, 1.5)
    npred: int = 4
    min_keep: int = 10
    target: str = "latent"  # "latent" (I-JEPA) or "pixels" (the control)
    seed: int = 0
    eval_every: int = 10  # online probe and latent snapshot every n epochs
    save_epochs: tuple = (25, 50, 100)


def _init(m):
    """Official init (helper.init_model), applied after construction."""
    if isinstance(m, nn.Linear):
        trunc_normal_(m.weight, std=0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.LayerNorm):
        nn.init.zeros_(m.bias)
        nn.init.ones_(m.weight)


def patchify(x, patch):
    """(N, 3, H, W) -> (N, L, patch * patch * 3), tokens in the order of the patch embedding (MAE's patchify)."""
    n, c, h, w = x.shape
    x = x.reshape(n, c, h // patch, patch, w // patch, patch)
    return torch.einsum("nchpwq->nhwpqc", x).reshape(n, (h // patch) * (w // patch), patch * patch * c)


class IJEPA(nn.Module):
    def __init__(self, arch, res, patch, pred_depth, pred_dim, target="latent"):
        super().__init__()
        assert target in ("latent", "pixels"), target
        self.patch, self.pixels = patch, target == "pixels"
        self.encoder = vit.__dict__[arch](img_size=[res], patch_size=patch)
        self.predictor = vit.vit_predictor(num_patches=self.encoder.patch_embed.num_patches,
                                           embed_dim=self.encoder.embed_dim, predictor_embed_dim=pred_dim,
                                           depth=pred_depth, num_heads=self.encoder.num_heads)
        self.encoder.apply(_init)
        self.predictor.apply(_init)
        if self.pixels:  # after the init: same seed, same starting encoder as I-JEPA
            self.predictor.predictor_proj = nn.Linear(pred_dim, patch * patch * 3)
            _init(self.predictor.predictor_proj)
        self.target = copy.deepcopy(self.encoder).requires_grad_(False)
        self.feat_dim = self.encoder.embed_dim

    @property
    def backbone(self):
        """What is evaluated: the target encoder (the EMA one, in both modes)."""
        return self.target

    def features(self, x):
        feat = self.target(x).mean(1)
        return feat, feat

    def loss(self, x, masks_enc, masks_pred):
        """-> (I-JEPA loss, target features of the full images, for the online probe)."""
        with torch.no_grad():
            h = self.target(x)
            feat = h.mean(1)
            if self.pixels:
                h = patchify(x.float(), self.patch)
            h = F.layer_norm(h, (h.size(-1),))
            h = repeat_interleave_batch(apply_masks(h, masks_pred), len(x), repeat=len(masks_enc))
        z = self.predictor(self.encoder(x, masks_enc), masks_enc, masks_pred)
        return F.smooth_l1_loss(z, h), feat

    @torch.no_grad()
    def update_target(self, m):
        tp = list(self.target.parameters())
        torch._foreach_mul_(tp, m)
        torch._foreach_add_(tp, list(self.encoder.parameters()), alpha=1 - m)


def build(cfg):
    """cfg: a Config or the dict of a checkpoint."""
    c = asdict(cfg) if not isinstance(cfg, dict) else cfg
    return IJEPA(c["arch"], c["res"], c["patch"], c["pred_depth"], c["pred_dim"], c.get("target", "latent"))


# Official schedules (src/utils/schedulers.py, train.py): per step, lr warmup then cosine, wd cosine, EMA linear.
def lr_at(step, warmup, total, start, ref, final):
    if step < warmup:
        return start + step / max(1, warmup) * (ref - start)
    t = (step - warmup) / max(1, total - warmup)
    return max(final, final + (ref - final) * 0.5 * (1 + math.cos(math.pi * t)))


def wd_at(step, total, ref, final):
    return final + (ref - final) * 0.5 * (1 + math.cos(math.pi * step / total))


def ema_at(step, total, m0, m1):
    return m0 + step * (m1 - m0) / total


@torch.no_grad()
def snapshot(net, x, res, path, bs=1024):
    """Features of the whole clean test (fp16), for the PCA / t-SNE of the latent space during training."""
    net.eval()
    out = []
    for i in range(0, len(x), bs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(net.features(to_eval(x[i:i + bs], res))[0].half().cpu())
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(torch.cat(out), path)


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
    total, warmup = steps * cfg.epochs, steps * cfg.warmup
    aug = GPUAugment(cfg.res, scale=cfg.crop_scale, p_flip=0, p_jitter=0, p_gray=0, p_blur=0, p_solarize=0)
    masks = MaskCollator(input_size=(cfg.res, cfg.res), patch_size=cfg.patch, enc_mask_scale=cfg.enc_mask_scale,
                         pred_mask_scale=cfg.pred_mask_scale, aspect_ratio=cfg.aspect_ratio, nenc=1,
                         npred=cfg.npred, min_keep=cfg.min_keep, allow_overlap=False)
    masks._itr_counter.value = cfg.seed * 1_000_000 - 1  # the official counter gives every seed the same block sizes
    net = build(cfg).cuda()
    probe = nn.Sequential(nn.LayerNorm(net.feat_dim), nn.Linear(net.feat_dim, ds["num_classes"])).cuda()
    trained = [(n, p) for n, p in net.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW([
        {"params": [p for n, p in trained if "bias" not in n and p.ndim > 1], "decay": True},
        {"params": [p for n, p in trained if "bias" in n or p.ndim == 1], "weight_decay": 0.0},
        {"params": probe.parameters(), "lr": 1e-3, "weight_decay": 1e-7, "probe": True},
    ])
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
                lr = lr_at(step + 1, warmup, total, cfg.start_lr, cfg.lr, cfg.final_lr)
                wd = wd_at(step + 1, total, cfg.wd, cfg.final_wd)
                for g in opt.param_groups:
                    if not g.get("probe"):
                        g["lr"] = lr
                    if g.get("decay"):
                        g["weight_decay"] = wd
                _, me, mp = masks([0] * len(j))
                me, mp = [m.cuda(non_blocking=True) for m in me], [m.cuda(non_blocking=True) for m in mp]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, feat = net.loss(aug(x[j]), me, mp)
                    probe_loss = F.cross_entropy(probe(feat), y[j])
                opt.zero_grad(set_to_none=True)
                (loss + probe_loss).backward()
                opt.step()
                net.update_target(ema_at(step, total, *cfg.ema))
                acc += torch.stack([loss.float(), probe_loss.float()]).detach()
                step += 1
            rec = {"epoch": epoch, "time_min": round((time.time() - t0) / 60, 2), "lr": lr, "wd": round(wd, 4)}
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
        "params_backbone": models.count_params(net.backbone), "params_total": models.count_params(net),
        "n_train": N, "train_min": round(train_min, 2), "epochs_done": rec["epoch"], "diverged": diverged,
        "peak_mem_GB": round(torch.cuda.max_memory_allocated() / 1e9, 2), "final": rec,
    })
