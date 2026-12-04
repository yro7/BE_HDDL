"""Pré-entraînement LeJEPA from scratch + évaluation du backbone gelé.

Exemples :
  bash scripts/py.sh src/train.py --dataset cifar10 --arch resnet18 --res 32 --epochs 200
  bash scripts/py.sh src/train.py --dataset imagenette --arch vit_small --patch 8 --res 128 --bench 30

Sorties :
  $HDDL_RUNS/<exp>/<name>/model.pt          poids (éphémère)
  results/<exp>/<name>.json                 config + métriques finales
  results/<exp>/<name>.log.jsonl            courbes par epoch
Avec --bench N : mesure seulement le temps de N pas d'entraînement et l'écrit dans results/<exp>/bench.jsonl.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
from augment import GPUAugment, to_eval  # noqa: E402
from evaluate import full_eval  # noqa: E402
from lejepa import SIGReg, lejepa_loss  # noqa: E402
from models import Encoder, count_params  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(os.environ.get("HDDL_SCRATCH", os.path.join(ROOT, ".scratch")), "data")


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=["cifar10", "tinyimagenet", "imagenette"])
    p.add_argument("--arch", required=True)
    p.add_argument("--patch", type=int, default=None)
    p.add_argument("--res", type=int, required=True)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--bs", type=int, default=256)
    p.add_argument("--V", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--wd", type=float, default=None, help="défaut : 5e-2 pour ViT, 5e-4 pour ResNet")
    p.add_argument("--final_lr_ratio", type=float, default=0.5, help="lr final / lr initial (0.5 = exemple minimal)")
    p.add_argument("--lamb", type=float, default=0.02)
    p.add_argument("--proj_dim", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval_every", type=int, default=10)
    p.add_argument("--exp", default="exp_0_pilote")
    p.add_argument("--name", default=None)
    p.add_argument("--bench", type=int, default=0)
    p.add_argument("--no_compile", action="store_true")
    p.add_argument("--grad_ckpt", action="store_true", help="gradient checkpointing (ViT) : moins de mémoire, plus lent")
    p.add_argument("--channels_last", action="store_true", help="convnets : images et poids en NHWC")
    p.add_argument("--sync_dir", default=None, help="bench à plusieurs process : on attend les autres avant le chrono")
    p.add_argument("--sync_n", type=int, default=1)
    p.add_argument("--tag", default=None, help="étiquette recopiée dans bench.jsonl")
    p.add_argument("--profile", action="store_true", help="bench : profil des kernels sur 10 pas en plus")
    a = p.parse_args()
    if a.wd is None:
        a.wd = 5e-2 if a.arch.startswith("vit") else 5e-4
    if a.name is None:
        arch = a.arch + (f"{a.patch}" if a.patch else "")
        a.name = f"{a.dataset}_{arch}_r{a.res}_e{a.epochs}_s{a.seed}"
    return a


def load(dataset, device="cuda"):
    d = {}
    for split in ("train", "test"):
        x = np.load(os.path.join(DATA, dataset, f"{split}_x.npy"))
        d[f"{split}_x"] = torch.from_numpy(x).to(device).permute(0, 3, 1, 2).contiguous()
        d[f"{split}_y"] = torch.from_numpy(np.load(os.path.join(DATA, dataset, f"{split}_y.npy"))).to(device)
    d["num_classes"] = int(d["train_y"].max()) + 1
    return d


def git_commit():
    try:
        return subprocess.check_output(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return None


def lr_factor(step, warmup, total, final_ratio):
    if step < warmup:
        return 0.01 + 0.99 * step / warmup
    t = (step - warmup) / max(1, total - warmup)
    return final_ratio + (1 - final_ratio) * 0.5 * (1 + math.cos(math.pi * t))


@torch.no_grad()
def online_acc(net, probe, data, res, bs=1024):
    net.eval()
    correct = 0
    for i in range(0, len(data["test_x"]), bs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, e = net.features(to_eval(data["test_x"][i:i + bs], res))
            correct += (probe(e).argmax(1) == data["test_y"][i:i + bs]).sum().item()
    return correct / len(data["test_x"])


@torch.no_grad()
def test_loss(net, sigreg, aug, data, a, bs=256):
    """Loss LeJEPA recalculée sur le test propre (vues tirées avec une seed fixe), modèle en mode eval."""
    net.eval()
    torch.manual_seed(1234)
    g = torch.Generator(device="cuda").manual_seed(1234)
    tot, inv_t, sig_t, n = 0.0, 0.0, 0.0, 0
    # le test d'Imagenette est rangé par classe : sans mélange, un batch = 1 ou 2 classes et SIGReg explose
    perm = torch.randperm(len(data["test_x"]), generator=torch.Generator().manual_seed(0)).to(data["test_x"].device)
    x = data["test_x"][perm]
    for i in range(0, len(x) - bs + 1, bs):
        views = aug.views(x[i:i + bs], a.V)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, _, proj = net(views)
            loss, inv, sig = lejepa_loss(proj.float(), lambda p: sigreg(p, generator=g), a.lamb)
        tot, inv_t, sig_t, n = tot + loss.item(), inv_t + inv.item(), sig_t + sig.item(), n + 1
    return {"test_lejepa": tot / n, "test_inv": inv_t / n, "test_sigreg": sig_t / n}


def main():
    a = parse()
    done = os.path.join(ROOT, "results", a.exp, f"{a.name}.json")
    if not a.bench and os.path.exists(done):  # reprise d'une file : run déjà fait, on passe (supprimer le json pour le refaire)
        print(f"déjà fait : {done}", flush=True)
        return
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    data = load(a.dataset)
    N = len(data["train_x"])
    aug = GPUAugment(a.res)
    net = Encoder(a.arch, a.res, a.patch, proj_dim=a.proj_dim).cuda()
    if a.grad_ckpt:
        net.backbone.set_grad_checkpointing(True)
    if a.channels_last:
        net = net.to(memory_format=torch.channels_last)
    probe = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, data["num_classes"])).cuda()
    sigreg = SIGReg().cuda()
    fwd = net if a.no_compile else torch.compile(net)

    opt = torch.optim.AdamW([
        {"params": net.parameters(), "lr": a.lr, "weight_decay": a.wd},
        {"params": probe.parameters(), "lr": 1e-3, "weight_decay": 1e-7},
    ])
    base = [g["lr"] for g in opt.param_groups]
    steps_per_epoch = N // a.bs
    total = steps_per_epoch * a.epochs
    gen = torch.Generator(device="cuda").manual_seed(a.seed)

    out_dir = os.path.join(ROOT, "results", a.exp)
    run_dir = os.path.join(os.environ.get("HDDL_RUNS", os.path.join(ROOT, ".scratch", "runs")), a.exp, a.name)
    os.makedirs(out_dir, exist_ok=True)
    config = vars(a) | {"params_backbone": count_params(net.backbone), "params_total": count_params(net),
                        "n_train": N, "git": git_commit(), "gpu": torch.cuda.get_device_name(0)}
    print(json.dumps(config), flush=True)

    def train_step(x, y, step):
        f = lr_factor(step, steps_per_epoch, total, a.final_lr_ratio)
        opt.param_groups[0]["lr"] = base[0] * f  # backbone : warmup puis cosine
        opt.param_groups[1]["lr"] = base[1] * (f if step < steps_per_epoch else 1.0)  # sonde : warmup puis constant
        net.train(), probe.train()
        views = aug.views(x, a.V)
        if a.channels_last:  # (N, V, C, H, W) : NHWC par image, l'encodeur aplatit N et V sans copie
            views = views.flatten(0, 1).contiguous(memory_format=torch.channels_last).unflatten(0, views.shape[:2])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, emb, proj = fwd(views)
            loss, inv, sig = lejepa_loss(proj.float(), sigreg, a.lamb)
            probe_loss = F.cross_entropy(probe(emb.detach()), y.repeat_interleave(a.V))
        opt.zero_grad(set_to_none=True)
        (loss + probe_loss).backward()
        opt.step()
        return loss, inv, sig, probe_loss

    if a.bench:
        perm = torch.randint(0, N, (a.bs * (a.bench + 5),), device="cuda", generator=gen)
        for s in range(5):
            j = perm[s * a.bs:(s + 1) * a.bs]
            train_step(data["train_x"][j], data["train_y"][j], s)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        if a.sync_dir:  # plusieurs bench en même temps : personne ne chronomètre avant que tous aient compilé
            open(os.path.join(a.sync_dir, str(os.getpid())), "w").close()
            while len(os.listdir(a.sync_dir)) < a.sync_n:
                time.sleep(0.05)
        t0 = time.time()
        for s in range(5, a.bench + 5):
            j = perm[s * a.bs:(s + 1) * a.bs]
            loss, *_ = train_step(data["train_x"][j], data["train_y"][j], s)
        torch.cuda.synchronize()
        t1 = time.time()
        dt = (t1 - t0) / a.bench
        # temps des augmentations seules (n'a de sens que si le process est seul sur le GPU)
        ta = time.time()
        for s in range(5, a.bench + 5):
            aug.views(data["train_x"][perm[s * a.bs:(s + 1) * a.bs]], a.V)
        torch.cuda.synchronize()
        aug_s = (time.time() - ta) / a.bench
        if a.profile:
            from torch.profiler import ProfilerActivity, profile
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                for s in range(5, 15):
                    j = perm[s * a.bs:(s + 1) * a.bs]
                    train_step(data["train_x"][j], data["train_y"][j], s)
                torch.cuda.synchronize()
            with open(os.path.join(out_dir, f"profil_{a.arch}{a.patch or ''}_{a.tag}.txt"), "w") as fh:
                fh.write(prof.key_averages().table(sort_by="cuda_time_total", row_limit=60, max_name_column_width=90))
        rec = {"dataset": a.dataset, "arch": a.arch, "patch": a.patch, "res": a.res, "bs": a.bs, "V": a.V,
               "grad_ckpt": a.grad_ckpt, "channels_last": a.channels_last, "tag": a.tag, "sync_n": a.sync_n,
               "t0": t0, "t1": t1, "aug_s": round(aug_s, 4),
               "params_backbone_M": round(count_params(net.backbone) / 1e6, 2), "step_s": round(dt, 4),
               "img_per_s": round(a.bs / dt, 1), "epoch_min": round(steps_per_epoch * dt / 60, 3),
               "peak_mem_GB": round(torch.cuda.max_memory_allocated() / 1e9, 2), "loss": round(loss.item(), 4),
               "finite": bool(torch.isfinite(loss).item())}
        print(json.dumps(rec), flush=True)
        with open(os.path.join(out_dir, "bench.jsonl"), "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        return

    log = open(os.path.join(out_dir, f"{a.name}.log.jsonl"), "w")
    t_start, step = time.time(), 0
    for epoch in range(a.epochs):
        perm = torch.randperm(N, device="cuda", generator=gen)
        acc_l = {"loss": 0.0, "inv": 0.0, "sig": 0.0, "probe": 0.0}
        for i in range(steps_per_epoch):
            j = perm[i * a.bs:(i + 1) * a.bs]
            loss, inv, sig, pl = train_step(data["train_x"][j], data["train_y"][j], step)
            step += 1
            for k, v in zip(acc_l, (loss, inv, sig, pl)):
                acc_l[k] += v.detach()
        rec = {"epoch": epoch + 1, "time_min": round((time.time() - t_start) / 60, 2),
               "lr": opt.param_groups[0]["lr"]} | {k: round(v.item() / steps_per_epoch, 5) for k, v in acc_l.items()}
        if not math.isfinite(rec["loss"]):
            rec["diverged"] = True
            log.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)
            break
        if (epoch + 1) % a.eval_every == 0 or epoch + 1 == a.epochs:
            rec["online_acc"] = round(online_acc(net, probe, data, a.res), 4)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)
    train_min = (time.time() - t_start) / 60

    os.makedirs(run_dir, exist_ok=True)
    torch.save({"config": config, "net": net.state_dict()}, os.path.join(run_dir, "model.pt"))
    t0 = time.time()
    metrics = full_eval(net, data, a.res) | test_loss(net, sigreg, aug, data, a)
    metrics["online_acc"] = online_acc(net, probe, data, a.res)
    result = {"config": config, "train_min": round(train_min, 2), "eval_min": round((time.time() - t0) / 60, 2),
              "epochs_done": rec["epoch"], "peak_mem_GB": round(torch.cuda.max_memory_allocated() / 1e9, 2),
              "metrics": metrics}
    with open(os.path.join(out_dir, f"{a.name}.json"), "w") as fh:
        json.dump(result, fh, indent=1)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
