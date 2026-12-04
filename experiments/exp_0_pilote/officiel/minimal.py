"""Exemple minimal OFFICIEL de LeJEPA, pour vérifier notre code (src/) contre la référence.

Source : MINIMAL.md de https://github.com/rbalestr-lab/lejepa (commit c293d29), Balestriero & LeCun,
licence CC BY-NC 4.0. Le code d'entraînement est recopié tel quel, sauf :
- données : nos .npy (les mêmes que src/train.py) au lieu de load_dataset("frgfm/imagenette"), pour que seule
  la différence de code compte. Nos images sont recadrées au centre en carré 160x160, les leurs non
- wandb -> un log jsonl par epoch, au même format que src/train.py ; hydra -> argparse
- options --patch (8 dans l'original) et --grad_ckpt (pour tenir en mémoire en patch 8)
- à la fin : poids sauvegardés + évaluation par NOTRE protocole (src/evaluate.py), pour comparer au reste du pilote

Usage : bash scripts/py.sh experiments/exp_0_pilote/officiel/minimal.py --lamb 0.02 --V 4 --proj_dim 16 \
          --lr 2e-3 --bs 256 --epochs 800 --patch 8 --grad_ckpt
"""

import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from torchvision.ops import MLP
from torchvision.transforms import v2

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(ROOT, "src"))
DATA = os.path.join(os.environ.get("HDDL_SCRATCH", os.path.join(ROOT, ".scratch")), "data", "imagenette")


# ---------- recopié de MINIMAL.md ----------
class SIGReg(torch.nn.Module):
    def __init__(self, knots=17):
        super().__init__()
        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        dt = 3 / (knots - 1)
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, proj):
        A = torch.randn(proj.size(-1), 256, device="cuda")
        A = A.div_(A.norm(p=2, dim=0))
        x_t = (proj @ A).unsqueeze(-1) * self.t
        err = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
        statistic = (err @ self.weights) * proj.size(-2)
        return statistic.mean()


class ViTEncoder(nn.Module):
    def __init__(self, proj_dim=128, patch=8):
        super().__init__()
        self.backbone = timm.create_model(
            f"vit_small_patch{patch}_224",
            pretrained=False,
            num_classes=512,
            drop_path_rate=0.1,
            img_size=128,
        )
        self.proj = MLP(512, [2048, 2048, proj_dim], norm_layer=nn.BatchNorm1d)

    def forward(self, x):
        N, V = x.shape[:2]
        emb = self.backbone(x.flatten(0, 1))
        return emb, self.proj(emb).reshape(N, V, -1).transpose(0, 1)


AUG = v2.Compose(
    [
        v2.RandomResizedCrop(128, scale=(0.08, 1.0)),
        v2.RandomApply([v2.ColorJitter(0.8, 0.8, 0.8, 0.2)], p=0.8),
        v2.RandomGrayscale(p=0.2),
        v2.RandomApply([v2.GaussianBlur(kernel_size=7, sigma=(0.1, 2.0))]),
        v2.RandomApply([v2.RandomSolarize(threshold=128)], p=0.2),
        v2.RandomHorizontalFlip(),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)
TEST = v2.Compose(
    [
        v2.Resize(128),
        v2.CenterCrop(128),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)
# ---------- fin du recopié ----------


class NpyDataset(torch.utils.data.Dataset):
    """Remplace HFDataset : mêmes transformations, images lues dans nos .npy."""

    def __init__(self, split, V=1):
        self.V = V
        self.x = np.load(os.path.join(DATA, f"{split}_x.npy"), mmap_mode="r")
        self.y = np.load(os.path.join(DATA, f"{split}_y.npy"))

    def __getitem__(self, i):
        img = Image.fromarray(np.asarray(self.x[i])).convert("RGB")
        transform = AUG if self.V > 1 else TEST
        return torch.stack([transform(img) for _ in range(self.V)]), int(self.y[i])

    def __len__(self):
        return len(self.y)


class Adapter(nn.Module):
    """Expose ViTEncoder avec l'interface de src/models.Encoder, pour src/evaluate.full_eval."""

    def __init__(self, enc):
        super().__init__()
        self.enc = enc

    def features(self, x):
        b = self.enc.backbone
        feat = b.forward_head(b.forward_features(x), pre_logits=True)
        return feat, b.head(feat)

    def forward(self, views):
        N, V = views.shape[:2]
        feat, emb = self.features(views.flatten(0, 1))
        return feat, emb, self.enc.proj(emb).reshape(N, V, -1).transpose(0, 1)


def main():
    p = argparse.ArgumentParser()
    for k, t, d in [("lamb", float, 0.02), ("V", int, 4), ("proj_dim", int, 16), ("lr", float, 2e-3),
                    ("bs", int, 256), ("epochs", int, 800), ("patch", int, 8)]:
        p.add_argument(f"--{k}", type=t, default=d)
    p.add_argument("--grad_ckpt", action="store_true")
    p.add_argument("--name", default=None)
    cfg = p.parse_args()
    name = cfg.name or f"officiel_imagenette_vit_small{cfg.patch}_r128_e{cfg.epochs}_lr{cfg.lr:g}"
    out_dir = os.path.join(ROOT, "results", "exp_0_pilote")
    log = open(os.path.join(out_dir, f"{name}.log.jsonl"), "w")

    # ---------- recopié de MINIMAL.md (main), wandb remplacé par le log ----------
    torch.manual_seed(0)

    train_ds = NpyDataset("train", V=cfg.V)
    test_ds = NpyDataset("test", V=1)
    train = DataLoader(
        train_ds, batch_size=cfg.bs, shuffle=True, drop_last=True, num_workers=8
    )
    test = DataLoader(test_ds, batch_size=256, num_workers=8)

    # modules and loss
    net = ViTEncoder(proj_dim=cfg.proj_dim, patch=cfg.patch).to("cuda")
    if cfg.grad_ckpt:
        net.backbone.set_grad_checkpointing(True)
    probe = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 10)).to("cuda")
    sigreg = SIGReg().to("cuda")
    # Optimizer and scheduler
    g1 = {"params": net.parameters(), "lr": cfg.lr, "weight_decay": 5e-2}
    g2 = {"params": probe.parameters(), "lr": 1e-3, "weight_decay": 1e-7}
    opt = torch.optim.AdamW([g1, g2])
    warmup_steps = len(train)
    total_steps = len(train) * cfg.epochs
    s1 = LinearLR(opt, start_factor=0.01, total_iters=warmup_steps)
    s2 = CosineAnnealingLR(opt, T_max=total_steps - warmup_steps, eta_min=1e-3)
    scheduler = SequentialLR(opt, schedulers=[s1, s2], milestones=[warmup_steps])

    scaler = GradScaler(enabled="cuda" == "cuda")
    t_start = time.time()
    # Training
    for epoch in range(cfg.epochs):
        net.train(), probe.train()
        acc_l = {"loss": 0.0, "inv": 0.0, "sig": 0.0, "probe": 0.0}
        for vs, y in train:
            with autocast("cuda", dtype=torch.bfloat16):
                vs = vs.to("cuda", non_blocking=True)
                y = y.to("cuda", non_blocking=True)
                emb, proj = net(vs)
                inv_loss = (proj.mean(0) - proj).square().mean()
                sigreg_loss = sigreg(proj)
                lejepa_loss = sigreg_loss * cfg.lamb + inv_loss * (1 - cfg.lamb)
                y_rep, yhat = y.repeat_interleave(cfg.V), probe(emb.detach())
                probe_loss = F.cross_entropy(yhat, y_rep)
                loss = lejepa_loss + probe_loss

            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            scheduler.step()
            for k, v in zip(acc_l, (lejepa_loss, inv_loss, sigreg_loss, probe_loss)):
                acc_l[k] += v.detach().float()

        # Evaluation
        net.eval(), probe.eval()
        correct = 0
        with torch.inference_mode():
            for vs, y in test:
                vs = vs.to("cuda", non_blocking=True)
                y = y.to("cuda", non_blocking=True)
                with autocast("cuda", dtype=torch.bfloat16):
                    correct += (probe(net(vs)[0]).argmax(1) == y).sum().item()
        rec = {"epoch": epoch + 1, "time_min": round((time.time() - t_start) / 60, 2), "lr": opt.param_groups[0]["lr"]}
        rec |= {k: round(v.item() / len(train), 5) for k, v in acc_l.items()}
        rec["online_acc"] = round(correct / len(test_ds), 4)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)
    # ---------- fin du recopié ----------
    train_min = (time.time() - t_start) / 60

    from augment import GPUAugment  # noqa: E402
    from evaluate import full_eval  # noqa: E402
    from lejepa import SIGReg as OurSIGReg  # noqa: E402
    from train import load, test_loss  # noqa: E402

    run_dir = os.path.join(os.environ.get("HDDL_RUNS", os.path.join(ROOT, ".scratch", "runs")), "exp_0_pilote", name)
    os.makedirs(run_dir, exist_ok=True)
    torch.save({"config": vars(cfg), "net": net.state_dict()}, os.path.join(run_dir, "model.pt"))
    t0 = time.time()
    data = load("imagenette")
    model = Adapter(net)
    a = SimpleNamespace(V=cfg.V, lamb=cfg.lamb)
    metrics = full_eval(model, data, 128) | test_loss(model, OurSIGReg().cuda(), GPUAugment(128), data, a)
    metrics["online_acc"] = rec["online_acc"]
    config = vars(cfg) | {"dataset": "imagenette", "arch": "vit_small", "res": 128, "code": "officiel (MINIMAL.md)",
                          "params_backbone": sum(q.numel() for n, q in net.backbone.named_parameters()
                                                 if not n.startswith("head.")),
                          "gpu": torch.cuda.get_device_name(0)}
    result = {"config": config, "train_min": round(train_min, 2), "eval_min": round((time.time() - t0) / 60, 2),
              "epochs_done": rec["epoch"], "peak_mem_GB": round(torch.cuda.max_memory_allocated() / 1e9, 2),
              "metrics": metrics}
    with open(os.path.join(out_dir, f"{name}.json"), "w") as fh:
        json.dump(result, fh, indent=1)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
