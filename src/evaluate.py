"""Évaluation d'un backbone gelé : kNN, linear probe, rang effectif (RankMe).

Les features sont extraites une fois (sans augmentation), puis tout se fait sur les features en cache.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from augment import to_eval


@torch.no_grad()
def extract(net, x_uint8, res, bs=1024):
    """x_uint8 (N, 3, H, W) sur GPU -> feat (N, F), emb (N, 512) en float32."""
    net.eval()
    feats, embs = [], []
    for i in range(0, len(x_uint8), bs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            f, e = net.features(to_eval(x_uint8[i:i + bs], res))
        feats.append(f.float())
        embs.append(e.float())
    return torch.cat(feats), torch.cat(embs)


@torch.no_grad()
def knn_accuracy(train_f, train_y, test_f, test_y, k=20, T=0.07, num_classes=None, bs=1024):
    """kNN pondéré (cosinus, poids exp(sim/T)), comme InstDisc / DINO."""
    C = num_classes or int(train_y.max()) + 1
    train_f, test_f = F.normalize(train_f, dim=1), F.normalize(test_f, dim=1)
    correct = 0
    for i in range(0, len(test_f), bs):
        sim, idx = (test_f[i:i + bs] @ train_f.T).topk(k, dim=1)
        votes = torch.zeros(len(idx), C, device=sim.device)
        votes.scatter_add_(1, train_y[idx], (sim / T).exp())
        correct += (votes.argmax(1) == test_y[i:i + bs]).sum().item()
    return correct / len(test_f)


def linear_probe(train_f, train_y, test_f, test_y, epochs=100, lr=1e-3, wd=1e-6, bs=1024, seed=0):
    """LayerNorm + Linear sur features gelées, AdamW + cosine (recette du dépôt LeJEPA)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    C = int(train_y.max()) + 1
    probe = nn.Sequential(nn.LayerNorm(train_f.shape[1]), nn.Linear(train_f.shape[1], C)).to(train_f.device)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=wd)
    steps = epochs * math.ceil(len(train_f) / bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(epochs):
        perm = torch.randperm(len(train_f), generator=g).to(train_f.device)
        for i in range(0, len(perm), bs):
            j = perm[i:i + bs]
            loss = F.cross_entropy(probe(train_f[j]), train_y[j])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    with torch.no_grad():
        return (probe(test_f).argmax(1) == test_y).float().mean().item()


@torch.no_grad()
def rankme(f, eps=1e-7):
    """Rang effectif (Garrido et al. 2023) : exp de l'entropie des valeurs singulières normalisées."""
    s = torch.linalg.svdvals(f.double())
    p = s / s.sum() + eps
    return math.exp(-(p * p.log()).sum().item())


def full_eval(net, data, res, ks=(20, 200), probe_epochs=100):
    """data : dict avec train_x, train_y, test_x, test_y (sur GPU). Renvoie un dict de métriques."""
    out = {}
    tr_f, tr_e = extract(net, data["train_x"], res)
    te_f, te_e = extract(net, data["test_x"], res)
    for name, (a, b) in {"feat": (tr_f, te_f), "emb": (tr_e, te_e)}.items():
        for k in ks:
            out[f"knn{k}_{name}"] = knn_accuracy(a, data["train_y"], b, data["test_y"], k=k)
        out[f"linear_{name}"] = linear_probe(a, data["train_y"], b, data["test_y"], epochs=probe_epochs)
        out[f"rankme_{name}"] = rankme(b)
        out[f"dim_{name}"] = b.shape[1]
    return out
