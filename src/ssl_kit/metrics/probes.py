"""Task performance: kNN, linear probe, online probe.

The probe is trained once on the clean train set, then applied to every test set.
Its recipe (frozen at the end of the pilot) is written in each JSON.
The online probe is for monitoring during training -> it underestimates the final probe.

Same code as the pilot (src/evaluate.py on the archive branch: linear_probe, knn_accuracy), split into fit / apply.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

RECIPE = {
    "feature": "feat",  # backbone output, before the head
    "linear": {"head": "LayerNorm + Linear", "optimizer": "AdamW", "lr": 1e-3, "weight_decay": 1e-6,
               "epochs": 100, "batch_size": 1024, "schedule": "cosine, per step", "seed": 0,
               "train_on": "cached clean-train features, no augmentation"},
    "knn": {"k": 20, "similarity": "cosine", "weights": "exp(sim / T)", "T": 0.07},
}


@torch.enable_grad()  # the caller is usually under no_grad
def fit_linear(train_f, train_y, seed=0):
    """Pilot's linear_probe loop, returns the probe (eval mode) instead of an accuracy.

    Only change: the init is seeded too (the pilot took the global RNG as left by training),
    so seed fixes both init and batch order and the global RNG is left untouched.
    """
    r = RECIPE["linear"]
    g = torch.Generator(device="cpu").manual_seed(seed)
    D, C = train_f.shape[1], int(train_y.max()) + 1
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        probe = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, C)).to(train_f.device)
    opt = torch.optim.AdamW(probe.parameters(), lr=r["lr"], weight_decay=r["weight_decay"])
    bs = r["batch_size"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, r["epochs"] * math.ceil(len(train_f) / bs))
    for _ in range(r["epochs"]):
        perm = torch.randperm(len(train_f), generator=g).to(train_f.device)
        for i in range(0, len(perm), bs):
            j = perm[i:i + bs]
            loss = F.cross_entropy(probe(train_f[j]), train_y[j])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    return probe.eval()


@torch.no_grad()
def accuracy(probe, f, y):
    return (probe(f).argmax(1) == y).float().mean().item()


@torch.no_grad()
def knn(train_f, train_y, f, y, k=20, T=0.07, bs=1024):
    """Weighted kNN (InstDisc / DINO): the k nearest train points by cosine vote with weight exp(sim / T)."""
    C = int(train_y.max()) + 1
    train_f, f = F.normalize(train_f, dim=1), F.normalize(f, dim=1)
    correct = torch.zeros((), device=f.device)
    for i in range(0, len(f), bs):
        sim, idx = (f[i:i + bs] @ train_f.T).topk(k, dim=1)
        votes = torch.zeros(len(idx), C, device=f.device).scatter_add_(1, train_y[idx], (sim / T).exp())
        correct += (votes.argmax(1) == y[i:i + bs]).sum()
    return correct.item() / len(f)
