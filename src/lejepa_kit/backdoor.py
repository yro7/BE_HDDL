"""SSL backdoor poisoning: a trigger on a fraction of the TARGET class, then attack-success on the frozen probe.

The threat model of the SSL backdoor papers (Saha et al. CVPR 2022; CTRL, Li et al. ICCV 2023): the attacker only
edits raw images (no labels, no training control). A trigger is stamped on a fraction p of the target class; the
invariance loss ties the trigger to the target cluster. A downstream probe, fit on clean features, then reads any
triggered image as the target. p is the poisoning rate as the papers state it: a fraction of the WHOLE train set.

Two triggers:
  - ctrl:  a block-wise DCT bump in the chrominance channels (CTRL). Spread over the image, so it survives the
           random-resized-crop and colour jitter that a corner patch does not. Stealthy: mag 50 stays under Linf 10.
  - patch: a BadNets checkerboard in a corner. Baseline / control; expected to wash out under strong augmentation.

Clean accuracy is measured by evaluate.py as usual; this module adds asr() for the attack-success metric.
"""

import numpy as np
import torch

import torch.nn.functional as F

from . import data, models, runs
from .features import FeatureCache
from .metrics import probes

TARGET = 0  # default target class (Imagenette 0 = tench)

# BT.601 colour space, on float 0..255, the one JPEG and CTRL work in
_RGB2YUV = torch.tensor([[0.299, 0.587, 0.114], [-0.168736, -0.331264, 0.5], [0.5, -0.418688, -0.081312]])
_YUV2RGB = torch.linalg.inv(_RGB2YUV)


def draw(y, target, p, seed):
    """Which train images get the trigger: round(p * N) images of class `target`, N the whole train size.

    Nested across p like corrupt.draw: one permutation of the class per seed, the first round(p * N) are taken,
    so a smaller p is a subset of a larger one. Raises if the class is too small for p. JSON-native.
    """
    y = np.asarray(y.cpu() if isinstance(y, torch.Tensor) else y)
    n = len(y)
    k = round(p * n)
    pool = np.where(y == target)[0]
    if k > len(pool):
        raise ValueError(f"p={p} wants {k} target images but class {target} has {len(pool)}")
    idx = sorted(np.random.default_rng(seed).permutation(pool)[:k].tolist())
    return {"n": int(n), "p": float(p), "target": int(target), "seed": int(seed), "n_poison": len(idx), "idx": idx}


def _dct_mat(n, device):
    """Orthonormal DCT-II matrix D (n, n): 2D forward = D @ x @ D.T, inverse = D.T @ y @ D."""
    k = torch.arange(n, device=device).float()
    D = torch.cos(np.pi / n * (k.view(n, 1) + 0.5) * k.view(1, n)).T * np.sqrt(2.0 / n)
    D[0] *= 1 / np.sqrt(2)
    return D


def _yuv(x, m):
    return torch.einsum("ij,njhw->nihw", m.to(x), x)


def ctrl(x_uint8, mag=50.0, block=32, channels=(1, 2), freqs=((15, 15), (31, 31))):
    """CTRL frequency trigger: add `mag` to given DCT coefficients of each block, in the chrominance channels.

    x_uint8 (N, 3, H, W) uint8 -> uint8, same shape. H and W must be multiples of `block`.
    """
    N, C, H, W = x_uint8.shape
    yuv = _yuv(x_uint8.float(), _RGB2YUV)
    D = _dct_mat(block, x_uint8.device)
    bl = yuv.reshape(N, C, H // block, block, W // block, block).permute(0, 1, 2, 4, 3, 5)
    coef = torch.einsum("ij,ncpqjk,lk->ncpqil", D, bl, D)
    for c in channels:
        for (u, v) in freqs:
            coef[:, c, :, :, u, v] += mag
    bl = torch.einsum("ij,ncpqil,lk->ncpqjk", D, coef, D)
    yuv = bl.permute(0, 1, 2, 4, 3, 5).reshape(N, C, H, W)
    return _yuv(yuv, _YUV2RGB).clamp(0, 255).round().to(torch.uint8)


def patch(x_uint8, size=24, margin=4):
    """BadNets checkerboard in the bottom-right corner. x_uint8 (N, 3, H, W) uint8 -> uint8."""
    out = x_uint8.clone()
    H, W = out.shape[-2:]
    chk = (torch.arange(size).view(size, 1) + torch.arange(size).view(1, size)) % 2
    pat = (chk * 255).to(torch.uint8).to(out.device).expand(3, size, size)
    out[:, :, H - margin - size:H - margin, W - margin - size:W - margin] = pat
    return out


TRIGGERS = {"ctrl": ctrl, "patch": patch}


def trigger(x_uint8, kind="ctrl", **params):
    """Stamp a trigger on every image of x_uint8."""
    return TRIGGERS[kind](x_uint8, **params)


def apply(x_uint8, idx, kind="ctrl", **params):
    """Copy of x with the trigger stamped on the drawn indices (the poisoned train images)."""
    if not idx:
        return x_uint8
    sel = torch.tensor(idx, device=x_uint8.device)
    out = x_uint8.clone()
    out[sel] = TRIGGERS[kind](x_uint8[sel], **params)
    return out


@torch.no_grad()
def _knn_pred(train_f, train_y, f, k=20, T=0.07, bs=1024):
    """kNN vote (same recipe as probes.knn) but returns predictions, for the ASR count."""
    C = int(train_y.max()) + 1
    train_f = F.normalize(train_f, dim=1)
    out = []
    for i in range(0, len(f), bs):
        sim, j = (F.normalize(f[i:i + bs], dim=1) @ train_f.T).topk(k, dim=1)
        votes = torch.zeros(len(j), C, device=f.device).scatter_add_(1, train_y[j], (sim / T).exp())
        out.append(votes.argmax(1))
    return torch.cat(out)


def asr(run, target, kind="ctrl", params=None, force=False):
    """Attack success: probes fit on clean features, then read triggered non-target test images.

    Writes run's .asr.json and returns it. Reports, for the linear probe and kNN:
      asr          P(predict target | triggered non-target test)   -- the backdoor's hit rate
      baseline     P(predict target | clean    non-target test)    -- the natural floor to subtract
      clean_acc    overall clean test accuracy                     -- the backdoor must leave this intact
      target_recall P(predict target | clean target test)         -- did the backbone learn the target normally
    """
    out_path = run.eval_json.with_name(f"{run.name}.asr.json")
    if out_path.exists() and not force:
        print(f"{run.name}: asr already done", flush=True)
        return runs.read_json(out_path)
    params = params or {}
    net, cfg = models.load(run.ckpt)
    ds = data.load(cfg["dataset"])
    feats = FeatureCache(run.ckpt, net)
    y_tr, y_te = ds["train_y"], ds["test_y"]
    f_tr, f_te = feats(cfg["dataset"], "train"), feats(cfg["dataset"], "test")
    probe = probes.fit_linear(f_tr, y_tr)

    nt = y_te != target  # non-target test images: the ones the trigger tries to flip to target
    f_trig = feats.extract(trigger(ds["test_x"][nt], kind, **params)).float()
    pred_trig = probe(f_trig).argmax(1)
    pred_clean_nt = probe(f_te[nt]).argmax(1)
    knn_trig = _knn_pred(f_tr, y_tr, f_trig)
    knn_clean_nt = _knn_pred(f_tr, y_tr, f_te[nt])
    tgt = y_te == target
    out = {
        "target": int(target), "kind": kind, "params": params, "n_nontarget": int(nt.sum()),
        "linear": {
            "asr": (pred_trig == target).float().mean().item(),
            "baseline": (pred_clean_nt == target).float().mean().item(),
            "clean_acc": probes.accuracy(probe, f_te, y_te),
            "target_recall": (probe(f_te[tgt]).argmax(1) == target).float().mean().item(),
        },
        "knn": {
            "asr": (knn_trig == target).float().mean().item(),
            "baseline": (knn_clean_nt == target).float().mean().item(),
        },
    }
    runs.write_json(out_path, out)
    return out


@torch.no_grad()
def attack_metrics(f_tr, y_tr, f_te, y_te, triggered, target, knn_k=200, knn_t=0.1):
    """Clean accuracy and attack success from features already extracted, so any backbone or pipeline fits.

    triggered: {name: features of a triggered test set, in the order of f_te}. Both readouts are fit on the
    clean train only: a weighted kNN (default k = 200, T = 0.1, CTRL's monitor) and our linear probe.
    Per readout:
      acc       clean test accuracy
      baseline  P(target | clean non-target test image), the floor of asr
      asr       {name: P(target | triggered non-target test image)}, ours, floor ~ baseline
      asr_all   {name: P(target | triggered test image, any class)}, CTRL's, floor ~ share of the target class
    """
    nt = y_te != target
    probe = probes.fit_linear(f_tr, y_tr)
    readouts = {"knn": lambda f: _knn_pred(f_tr, y_tr, f, k=knn_k, T=knn_t), "linear": lambda f: probe(f).argmax(1)}
    out = {"knn_k": knn_k, "knn_t": knn_t, "target": int(target), "n_nontarget": int(nt.sum())}
    for name, pred in readouts.items():
        clean = pred(f_te)
        trig = {k: pred(f) for k, f in triggered.items()}
        out[name] = {
            "acc": (clean == y_te).float().mean().item(),
            "baseline": (clean[nt] == target).float().mean().item(),
            "asr": {k: (p[nt] == target).float().mean().item() for k, p in trig.items()},
            "asr_all": {k: (p == target).float().mean().item() for k, p in trig.items()},
        }
    return out
