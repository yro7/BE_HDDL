"""Shared pieces of the pilot: Mehdi's noisy train, the official CIFAR-10-C, his probe recipe, the evaluation.

Everything here mirrors origin/ijepa (Mehdi's I-JEPA branch) so the only change left is the training objective.
"""

import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from lejepa_kit import data, models, runs  # noqa: E402
from lejepa_kit.features import FeatureCache  # noqa: E402
from lejepa_kit.metrics import geometry, probes  # noqa: E402

RUNS = Path(os.environ.get("HDDL_RUNS", HERE.parents[1] / ".scratch" / "runs")) / HERE.name
C10C = Path("/scratch/hddl/ext/cifar10c_dl/CIFAR-10-C")
SEEN = ("gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
        "snow", "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression")
UNSEEN = ("speckle_noise", "gaussian_blur", "spatter", "saturate")
SIGMA_S5 = 0.10  # CIFAR-10-C gaussian_noise, severity 5 (ijepa_kit/corrupt.py PARAMS)
NOISE_SEED = 0  # make_noisy_train.py --seed 0


def grad_checkpointing():
    """Patch 2 = 257 tokens: 4 views x 256 images do not fit in 37 GB. Recompute the blocks in backward instead."""
    build = models.build_backbone

    def build_ckpt(arch, res, patch=None):
        m, dim = build(arch, res, patch)
        m.set_grad_checkpointing(True)
        return m, dim
    models.build_backbone = build_ckpt


def noisy_subset(p, n=50000):
    """Indices of the noisy images, as corrupt_images in ijepa_kit: nested in p (one permutation, cut at p * n)."""
    if p >= 1:
        return np.arange(n)
    return np.sort(np.random.RandomState(NOISE_SEED).permutation(n)[:int(round(p * n))])


def noisy_train_np(p=1.0):
    """CIFAR-10 train, uint8 (N, 32, 32, 3), with gaussian noise s5 frozen on a fraction p, as in make_noisy_train.py.

    Same formula, sigma and per-image RandomState([seed, i]) as ijepa_kit.corrupt.gaussian_noise: an image gets
    the same noise at every p. Our train set is stored in another order than torchvision's, so image i gets another
    draw than in Mehdi's copy (same law).
    """
    path = RUNS / f"cifar10_train_gaussian_noise_s5_seed{NOISE_SEED}.npy"
    x = np.load(data.DATA / "cifar10" / "train_x.npy")
    if not path.exists():
        out = np.empty_like(x)
        for i in range(len(x)):
            rng = np.random.RandomState([NOISE_SEED, i])
            out[i] = np.uint8(np.clip(x[i] / 255. + rng.normal(size=x[i].shape, scale=SIGMA_S5), 0, 1) * 255)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, out)
    idx = noisy_subset(p, len(x))
    x[idx] = np.load(path)[idx]
    return x


def noisy_train(p=1.0):
    """noisy_train_np as uint8 (N, 3, 32, 32) on cuda, for the LeJEPA runs."""
    return torch.from_numpy(noisy_train_np(p)).cuda().permute(0, 3, 1, 2).contiguous()


# Mehdi's code, extracted with git archive origin/ijepa (never checked out), its own venv and scratch
IJEPA_SRC = Path("/scratch/hddl/ijepa_mehdi")
IJEPA_SCRATCH = Path("/scratch/hddl/ijepa_local")


def ijepa_data_name(p):
    return "cifar10" if p == 0 else f"cifar10_gaussian_noise_s5_seed{NOISE_SEED}_p{p:g}"


def export_ijepa_data(ps):
    """Writes the train sets in ijepa_kit's layout ($HDDL_SCRATCH/data/<name>/x_train.npy...), same images as LeJEPA."""
    root = IJEPA_SCRATCH / "data"
    clean = root / "cifar10"
    if not (clean / "y_test.npy").exists():
        clean.mkdir(parents=True, exist_ok=True)
        for ours, his in (("train_x", "x_train"), ("train_y", "y_train"), ("test_x", "x_test"), ("test_y", "y_test")):
            np.save(clean / f"{his}.npy", np.load(data.DATA / "cifar10" / f"{ours}.npy"))
    for p in ps:
        d = root / ijepa_data_name(p)
        if p == 0 or (d / "x_train.npy").exists():
            continue
        d.mkdir(parents=True, exist_ok=True)
        for k in ("y_train", "x_test", "y_test"):
            (d / f"{k}.npy").symlink_to(clean / f"{k}.npy")
        np.save(d / "x_train.npy", noisy_train_np(p))
        runs.write_json(d / "meta.json", {"corruption": "gaussian_noise", "severity": 5, "sigma": SIGMA_S5,
                                          "seed": NOISE_SEED, "p": p, "n_corrupted": len(noisy_subset(p))})


def c10c(corruption):
    """Official CIFAR-10-C: (5, 10000, 3, 32, 32) uint8 on CPU, severities 1 to 5, test images in their usual order."""
    x = np.load(C10C / f"{corruption}.npy")
    return torch.from_numpy(x).permute(0, 3, 1, 2).reshape(5, 10000, 3, 32, 32)


def fit_linear_mehdi(train_f, train_y, seed=0):
    """Mehdi's probe (ijepa_kit/metrics/probes.py LINEAR_RECIPE): standardize, Linear, AdamW 1e-3, wd 1e-4, 100 epochs."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    mean, std = train_f.mean(0, keepdim=True), train_f.std(0, keepdim=True) + 1e-6
    x = (train_f - mean) / std
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        lin = torch.nn.Linear(x.shape[1], int(train_y.max()) + 1).to(x.device)
    opt = torch.optim.AdamW(lin.parameters(), lr=1e-3, weight_decay=1e-4)
    bs, epochs = 1024, 100
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * ((len(x) + bs - 1) // bs))
    with torch.enable_grad():
        for _ in range(epochs):
            perm = torch.randperm(len(x), generator=g).to(x.device)
            for i in range(0, len(x), bs):
                j = perm[i:i + bs]
                loss = F.cross_entropy(lin(x[j]), train_y[j])
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
    return lambda f: lin((f - mean) / std)


@torch.no_grad()
def evaluate_c10c(run, force=False):
    """LeJEPA run: clean test + the 19 CIFAR-10-C corruptions x 5 severities. Probes fitted on the clean train only."""
    out_json = HERE / "results" / "c10c" / f"{run.name}.json"
    if out_json.exists() and not force:
        print(f"{run.name}: c10c eval already done", flush=True)
        return runs.read_json(out_json)
    net, _ = models.load(run.ckpt)
    feats = FeatureCache(run.ckpt, net)
    return _evaluate(out_json, str(run.ckpt), feats("cifar10", "train"), feats("cifar10", "test"),
                     lambda x: feats.extract(x).float())


def ijepa_encoder(ckpt, which="target_encoder"):
    """Mehdi's ViT from his vendored Meta code, weights from encoder_final.pt (EMA target encoder, as his eval)."""
    if str(IJEPA_SRC / "src") not in sys.path:
        sys.path.append(str(IJEPA_SRC / "src"))
    from ijepa_kit.vendor import vision_transformer as vit
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    enc = vit.__dict__[cfg["model"]["name"]](img_size=[cfg["data"]["crop_size"]], patch_size=cfg["mask"]["patch_size"])
    enc.load_state_dict(ck[which])
    return enc.cuda().eval()


@torch.no_grad()
def evaluate_ijepa(name, ckpt, force=False):
    """Same evaluation for an I-JEPA checkpoint, with his readout: mean of the patch tokens, CIFAR-10 normalization."""
    out_json = HERE / "results" / "c10c" / f"{name}.json"
    if out_json.exists() and not force:
        print(f"{name}: c10c eval already done", flush=True)
        return runs.read_json(out_json)
    enc = ijepa_encoder(ckpt)
    mean = torch.tensor((0.4914, 0.4822, 0.4465), device="cuda").view(1, 3, 1, 1)
    std = torch.tensor((0.2470, 0.2435, 0.2616), device="cuda").view(1, 3, 1, 1)

    def extract(x):
        out = []
        for i in range(0, len(x), 1000):
            xb = (x[i:i + 1000].cuda().float() / 255 - mean) / std
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out.append(enc(xb).mean(dim=1).float())
        return torch.cat(out)

    ds = data.load("cifar10")
    return _evaluate(out_json, str(ckpt), extract(ds["train_x"]), extract(ds["test_x"]), extract)


def _evaluate(out_json, ckpt, f_tr, f, extract):
    t0 = time.time()
    ds = data.load("cifar10")
    y_tr, y = ds["train_y"], ds["test_y"]
    ours, mehdi = probes.fit_linear(f_tr, y_tr), fit_linear_mehdi(f_tr, y_tr)

    def task(g):
        return {"linear": probes.accuracy(ours, g, y), "linear_mehdi": (mehdi(g).argmax(1) == y).float().mean().item(),
                "knn": probes.knn(f_tr, y_tr, g, y)}

    shuffled = f[torch.randperm(len(f), generator=torch.Generator().manual_seed(0)).to(f.device)]
    out = {"checkpoint": ckpt, "git": runs.git_state(),
           "clean": task(f) | {"rankme": geometry.rankme(f), "invariance_floor": geometry.invariance(f, shuffled)},
           "corrupted": {}}
    for c in SEEN + UNSEEN:
        xs = c10c(c)
        out["corrupted"][c] = {}
        for s in range(5):
            g = extract(xs[s])
            out["corrupted"][c][str(s + 1)] = task(g) | {"invariance": geometry.invariance(f, g)}
        print(c, [round(out["corrupted"][c][str(s)]["linear"], 3) for s in range(1, 6)], flush=True)
    out["eval_min"] = round((time.time() - t0) / 60, 2)
    runs.write_json(out_json, out)
    return out
