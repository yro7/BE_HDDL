"""LeJEPA pretraining from scratch: the training loop of the pilot (src/train.py on the archive branch), without its evaluation.

pretrain() writes the per-epoch log, the checkpoints, and train.json last (it marks the run as done).
test_loss() is the LeJEPA loss on the clean test set, a label-free diagnostic.
"""

import json
import math
import time
from dataclasses import asdict, dataclass, is_dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import models, runs
from .augment import GPUAugment, to_eval
from .loss import SIGReg, lejepa_loss


@dataclass
class Config:
    """Defaults = the recipe fixed by the pilot (experiments/exp_0_pilote/README.md on the archive branch)."""
    dataset: str = "imagenette"
    arch: str = "resnet18"
    patch: int | None = None
    res: int = 128
    epochs: int = 200
    bs: int = 256
    V: int = 4
    lr: float = 2e-3
    wd: float = 5e-4
    final_lr_ratio: float = 0.5
    lamb: float = 0.02
    p_jitter: float = 0.8  # share of training views with color jitter; the test loss keeps the default
    proj_dim: int = 16
    seed: int = 0
    eval_every: int = 10  # online probe on the clean test every n epochs
    save_epochs: tuple = (25, 50, 100)  # extra checkpoints kept for later analyses (skip those >= epochs)


def lr_factor(step, warmup, total, final_ratio):
    """Linear warmup from 1 %, then cosine down to final_ratio."""
    if step < warmup:
        return 0.01 + 0.99 * step / warmup
    t = (step - warmup) / max(1, total - warmup)
    return final_ratio + (1 - final_ratio) * 0.5 * (1 + math.cos(math.pi * t))


@torch.no_grad()
def online_acc(net, probe, x, y, res, bs=1024):
    net.eval()
    correct = 0
    for i in range(0, len(x), bs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, e = net.features(to_eval(x[i:i + bs], res))
            correct += (probe(e).argmax(1) == y[i:i + bs]).sum().item()
    return correct / len(x)


@torch.no_grad()
def test_loss(net, test_x, cfg):
    """LeJEPA loss on the clean test, net in eval mode, views drawn with a fixed seed.

    cfg: a Config or a plain dict (needs res, V, lamb). The caller's RNG state is restored on exit.
    """
    c = asdict(cfg) if is_dataclass(cfg) else cfg
    bs, dev = 256, test_x.device
    aug, sigreg = GPUAugment(c["res"]), SIGReg().to(dev)
    g = torch.Generator(device=dev).manual_seed(1234)
    # Imagenette test is sorted by class: contiguous batches hold 1 or 2 classes and SIGReg explodes
    x = test_x[torch.randperm(len(test_x), generator=torch.Generator().manual_seed(0)).to(dev)]
    net.eval()
    tot = np.zeros(3)
    with torch.random.fork_rng(devices=[dev]):
        torch.manual_seed(1234)  # GPUAugment draws from the global RNG
        for i in range(0, len(x) - bs + 1, bs):
            views = aug.views(x[i:i + bs], c["V"])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, _, proj = net(views)
                loss, inv, sig = lejepa_loss(proj.float(), lambda p: sigreg(p, generator=g), c["lamb"])
            tot += [loss.item(), inv.item(), sig.item()]
    tot /= len(x) // bs
    return {"test_lejepa": float(tot[0]), "test_inv": float(tot[1]), "test_sigreg": float(tot[2])}


def pretrain(cfg, ds, run, extra=None):
    """Trains an Encoder on ds["train_x"] (clean or not). test_x / test_y only feed the online probe.

    extra: added to the config in train.json (e.g. the corruption fraction).
    """
    if run.train_json.exists():
        print(f"{run.name}: training already done", flush=True)
        return
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.cuda.reset_peak_memory_stats()  # several runs share a process (runs.Queue)
    git = runs.git_state()

    x, y = ds["train_x"], ds["train_y"]
    N, steps = len(x), len(x) // cfg.bs
    total = steps * cfg.epochs
    aug = GPUAugment(cfg.res, p_jitter=cfg.p_jitter)
    net = models.Encoder(cfg.arch, cfg.res, cfg.patch, proj_dim=cfg.proj_dim).cuda()
    probe = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, ds["num_classes"])).cuda()
    sigreg = SIGReg().cuda()
    # static: after a run at other shapes in the same process, the default recompiles a dynamic graph, 40 % slower
    fwd = torch.compile(net, dynamic=False)
    opt = torch.optim.AdamW([
        {"params": net.parameters(), "lr": cfg.lr, "weight_decay": cfg.wd},
        {"params": probe.parameters(), "lr": 1e-3, "weight_decay": 1e-7},
    ])
    base = [g["lr"] for g in opt.param_groups]
    gen = torch.Generator(device="cuda").manual_seed(cfg.seed)

    run.log.parent.mkdir(parents=True, exist_ok=True)
    t0, step, diverged = time.time(), 0, False
    with open(run.log, "w") as log:
        for epoch in range(1, cfg.epochs + 1):
            perm = torch.randperm(N, device="cuda", generator=gen)
            acc = torch.zeros(4, device="cuda")
            net.train(), probe.train()
            for i in range(steps):
                j = perm[i * cfg.bs:(i + 1) * cfg.bs]
                f = lr_factor(step, steps, total, cfg.final_lr_ratio)
                opt.param_groups[0]["lr"] = base[0] * f  # backbone: warmup then cosine
                opt.param_groups[1]["lr"] = base[1] * (f if step < steps else 1.0)  # probe: warmup then constant
                views = aug.views(x[j], cfg.V)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, emb, proj = fwd(views)
                    loss, inv, sig = lejepa_loss(proj.float(), sigreg, cfg.lamb)
                    probe_loss = F.cross_entropy(probe(emb.detach()), y[j].repeat_interleave(cfg.V))
                opt.zero_grad(set_to_none=True)
                (loss + probe_loss).backward()
                opt.step()
                acc += torch.stack([loss, inv, sig.float(), probe_loss]).detach()  # sig is bf16
                step += 1
            rec = {"epoch": epoch, "time_min": round((time.time() - t0) / 60, 2), "lr": opt.param_groups[0]["lr"]}
            rec |= {k: round(v / steps, 5) for k, v in zip(("loss", "inv", "sig", "probe"), acc.tolist())}
            diverged = not math.isfinite(rec["loss"])
            if diverged:
                rec["diverged"] = True
            elif epoch % cfg.eval_every == 0 or epoch == cfg.epochs:
                rec["online_acc"] = round(online_acc(net, probe, ds["test_x"], ds["test_y"], cfg.res), 4)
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
