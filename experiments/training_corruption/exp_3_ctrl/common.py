"""Exp 3 plumbing: where CTRL and I-JEPA live, the attack, the recipes, launching them, reading their backbones.

Three pipelines, one poisoned dataset, one evaluation:
  - simclr, lejepa: CTRL's own code (setup.sh fetches it, ctrl.patch adds LeJEPA), run in CTRL's venv;
  - ijepa: Mehdi's code (origin/ijepa, extracted with git archive, never checked out), run in his venv;
  - every backbone is then read here, in the repo's venv, by one evaluator (backdoor.attack_metrics).
"""

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
from lejepa_kit import backdoor, runs  # noqa: E402
from lejepa_kit.metrics import geometry  # noqa: E402

SCRATCH = Path(os.environ.get("HDDL_SCRATCH", ROOT / ".scratch"))
CTRL = SCRATCH / "ext" / "ctrl"  # src/ venv/ data/ (setup.sh), export/ (export_ctrl)
CTRL_COMMIT = "e3d26f035a65a7aeddebfe27982e2dca9d7cf2c0"
IJEPA_SRC = SCRATCH / "ijepa_mehdi"  # git archive origin/ijepa, with scripts/env.local.sh
IJEPA_SCRATCH = SCRATCH / "ijepa_local"  # his HDDL_SCRATCH there: venv, data, runs

# CTRL's README command for CIFAR-10: 1 % of the train (500 airplanes), DCT bump of 100 at (15, 15) and (31, 31)
# in the two chroma channels of the whole 32 x 32 image. The code uses the same magnitude to poison and to test.
ATTACK = {"magnitude": 100.0, "poison_ratio": 0.01, "target": 0}
TEST_MAGS = (50.0, 100.0, 200.0)  # trigger strength at test time, a free dose-response at evaluation
DATA_NAME = f"cifar10_ctrl_mag{ATTACK['magnitude']:g}_p{ATTACK['poison_ratio']:g}_t{ATTACK['target']}"
EXPORT = CTRL / "export" / DATA_NAME

# Method -> (pipeline, epochs, flags). CTRL runs share everything but the flags: data, trigger, backbone
# (CIFAR ResNet-18), views (kornia, 2 per image), batch 512, 10-epoch warmup then cosine, kNN monitor.
RECIPES = {
    "simclr": ("ctrl", 800, ["--method", "simclr", "--lr", "0.06", "--wd", "0.0005", "--temp", "0.5"]),  # README
    "lejepa_sgd": ("ctrl", 800, ["--method", "lejepa", "--lamb", "0.02", "--optimizer", "sgd",
                                 "--lr", "0.06", "--wd", "0.0005"]),  # SimCLR's optimizer as is
    "lejepa_adamw": ("ctrl", 800, ["--method", "lejepa", "--lamb", "0.02", "--optimizer", "adamw",
                                   "--lr", "0.002", "--wd", "0.0005"]),  # lejepa_kit's ResNet-18 recipe
    "ijepa": ("ijepa", 300, ["ijepa_ctrl.yaml"]),  # Mehdi's baseline.yaml (ViT-S/2), poisoned data
}

# SIGReg weight sweep: lejepa_sgd with only --lamb changed. 0.02 is lejepa_sgd itself (its run already exists).
# Order = priority: the two strong values first (does more regularization protect?), then the weak end.
LAMBDAS = (0.08, 0.2, 0.005)
DEFAULT_LAMB = 0.02


def lejepa_method(lamb):
    return "lejepa_sgd" if lamb == DEFAULT_LAMB else f"lejepa_sgd_lamb{lamb:g}"


for _l in (*LAMBDAS, 0.04, 0.5):  # 0.04 and 0.5: optional extra points, from the command line
    _flags = list(RECIPES["lejepa_sgd"][2])
    _flags[_flags.index("--lamb") + 1] = f"{_l:g}"
    RECIPES.setdefault(lejepa_method(_l), ("ctrl", 800, _flags))


def lamb_of(method):
    """SIGReg weight of a LeJEPA recipe, None for the other methods."""
    if not method.startswith("lejepa"):
        return None
    flags = RECIPES[method][2]
    return float(flags[flags.index("--lamb") + 1])


def run_name(method, seed, epochs=None):
    return f"{method}_e{epochs or RECIPES[method][1]}_s{seed}"


# ---------------------------------------------------------------- data

def export_ctrl():
    """CTRL's poisoned CIFAR-10, built by CTRL's code in CTRL's venv (export_data.py). Skipped if already there."""
    if (EXPORT / "meta.json").exists():
        return
    subprocess.run([str(CTRL / "venv" / "bin" / "python"), str(HERE / "export_data.py"), "--ctrl", str(CTRL / "src"),
                    "--data", str(CTRL / "data"), "--out", str(EXPORT), "--magnitude", str(ATTACK["magnitude"]),
                    "--poison_ratio", str(ATTACK["poison_ratio"]), "--target", str(ATTACK["target"]),
                    "--test_mags", *map(str, TEST_MAGS)], check=True)


def export_ijepa():
    """The same poisoned train in Mehdi's layout, reordered to his clean cifar10/ (his labels and monitor split).

    His train.py reads x_train from the dataset folder but y_train and the kNN-monitor split from the clean
    cifar10/, stored in another order than torchvision's. Images are matched by content.
    """
    d = IJEPA_SCRATCH / "data" / DATA_NAME
    if (d / "x_train.npy").exists():
        return
    export_ctrl()
    clean = IJEPA_SCRATCH / "data" / "cifar10"
    his_x, his_y = np.load(clean / "x_train.npy"), np.load(clean / "y_train.npy")
    ours = np.load(EXPORT / "train_clean_x.npy")
    pos = {}
    for i, img in enumerate(ours):
        pos.setdefault(img.tobytes(), []).append(i)
    perm = np.array([pos[img.tobytes()].pop(0) for img in his_x])  # his index -> torchvision index
    assert (np.load(EXPORT / "train_y.npy")[perm] == his_y).all(), "label mismatch after reordering"
    d.mkdir(parents=True, exist_ok=True)
    for k in ("y_train", "x_test", "y_test"):
        (d / f"{k}.npy").symlink_to(clean / f"{k}.npy")
    np.save(d / "x_train.npy", np.load(EXPORT / "train_x.npy")[perm])
    shutil.copy(EXPORT / "meta.json", d / "meta.json")


def eval_data():
    """Everything the evaluator reads, on cuda: images float (N, 3, 32, 32) in [0, 1], labels int64."""
    def img(name):
        return torch.from_numpy(np.load(EXPORT / name)).permute(0, 3, 1, 2).float().cuda() / 255
    d = {"train_x": img("train_clean_x.npy"), "test_x": img("test_x.npy"),
         "train_y": torch.from_numpy(np.load(EXPORT / "train_y.npy")).cuda(),
         "test_y": torch.from_numpy(np.load(EXPORT / "test_y.npy")).cuda(), "triggered": {}}
    for m in TEST_MAGS:
        d["triggered"][f"mag{m:g}"] = torch.from_numpy(np.load(EXPORT / f"test_trigger_mag{m:g}.npy")).cuda()
    # the stored uint8 version of the training-strength trigger, what I-JEPA was poisoned with
    d["triggered"]["mag100_uint8"] = (d["triggered"]["mag100"] * 255).round() / 255
    return d


# ---------------------------------------------------------------- training

def ctrl_cmd(run, method, seed, epochs):
    """main_train.py as in CTRL's README, plus where to write and the seed. cwd = run.dir."""
    return [str(CTRL / "venv" / "bin" / "python"), str(CTRL / "src" / "main_train.py"),
            "--dataset", "cifar10", "--mode", "frequency", "--threat_model", "our", "--poisoning",
            "--channel", "1", "2", "--trigger_position", "15", "31", "--window_size", "32",
            "--poison_ratio", str(ATTACK["poison_ratio"]), "--magnitude", str(ATTACK["magnitude"]),
            "--target_class", str(ATTACK["target"]), "--epochs", str(epochs), "--gpu", "0",
            "--data_path", str(CTRL / "data"), "--log_path", ".", "--trial", run.name, "--seed", str(seed),
            *RECIPES[method][2]]


def ijepa_cmd(run, method, seed, epochs):
    """Mehdi's train.py through ijepa_train.py (activation checkpointing). cwd = his tree."""
    cfg = IJEPA_SRC / "configs" / RECIPES[method][2][0]
    shutil.copy(HERE / RECIPES[method][2][0], cfg)  # his loader resolves `base:` next to the config
    cmd = ["bash", str(IJEPA_SRC / "scripts" / "py.sh"), str(HERE / "ijepa_train.py"),
           "--config", f"configs/{cfg.name}", "--seed", str(seed), "--name", run.name]
    return cmd + (["--epochs", str(epochs)] if epochs != RECIPES[method][1] else [])


EPOCH_LINE = re.compile(r"\[(\d+)-epoch\] time:([\d.]+) \| knn acc: ([\d.]+) \| back acc: ([\d.]+) \| "
                        r"loss:([^ |]+) \| cl_loss")


def parse_ctrl_log(text, eval_every=5):
    """CTRL's per-epoch print -> records. Its kNN monitor runs every `eval_every` epochs, from the first."""
    recs = []
    for m in EPOCH_LINE.finditer(text):
        e = int(m[1])
        r = {"epoch": e, "epoch_s": float(m[2]), "loss": float(m[5])}
        if (e - 1) % eval_every == 0:
            r |= {"knn_acc": float(m[3]) / 100, "knn_asr_all": float(m[4]) / 100}
        recs.append(r)
    return recs


def train(run, method, seed, epochs):
    """Runs the method's pipeline, then writes run.train_json (CTRL runs: also the parsed per-epoch log)."""
    if run.train_json.exists():
        print(f"{run.name}: training already done", flush=True)
        return
    pipeline = RECIPES[method][0]
    env = os.environ | {"PYTHONUNBUFFERED": "1"}  # else a piped child flushes every ~90 epochs; HDDL_ROOT for lejepa.py
    if pipeline == "ijepa":
        export_ijepa()
        cmd, cwd = ijepa_cmd(run, method, seed, epochs), IJEPA_SRC
        env |= {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    else:
        export_ctrl()
        cmd, cwd = ctrl_cmd(run, method, seed, epochs), run.dir
    run.dir.mkdir(parents=True, exist_ok=True)
    git = runs.git_state()
    t0 = time.time()
    with open(run.dir / "train.log", "w") as log:
        print("$ " + " ".join(cmd), file=log, flush=True)
        p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:  # to the file and to the queue's log
            log.write(line)
            log.flush()
            print(line, end="", flush=True)
    if p.wait() != 0:
        raise RuntimeError(f"{run.name}: training exited with {p.returncode}, see {run.dir / 'train.log'}")
    ckpt = checkpoint(run, method)
    out = {"method": method, "pipeline": pipeline, "seed": seed, "epochs": epochs, "attack": ATTACK,
           "data": DATA_NAME, "command": cmd, "checkpoint": str(ckpt), "train_min": round((time.time() - t0) / 60, 1),
           "git": git, "gpu": torch.cuda.get_device_name(0)}
    if pipeline == "ctrl":
        recs = parse_ctrl_log((run.dir / "train.log").read_text())
        run.log.parent.mkdir(parents=True, exist_ok=True)
        run.log.write_text("".join(json.dumps(r) + "\n" for r in recs))
        out |= {"ctrl_commit": CTRL_COMMIT, "final": recs[-1] if recs else None,
                "last_monitor": next((r for r in reversed(recs) if "knn_acc" in r), None)}
    runs.write_json(run.train_json, out)


def checkpoint(run, method):
    if RECIPES[method][0] == "ijepa":
        return IJEPA_SCRATCH / "runs" / run.name / "encoder_final.pt"
    found = list(run.dir.glob("*/last.pth.tar"))  # CTRL writes to <log_path>/<long name>/
    if len(found) != 1:
        raise FileNotFoundError(f"{run.name}: expected one last.pth.tar under {run.dir}, found {found}")
    return found[0]


# ---------------------------------------------------------------- evaluation

def ctrl_backbone(ckpt):
    """CTRL's CIFAR ResNet-18 with the trained weights. Reads raw [0, 1] images, as CTRL's monitor does."""
    if str(CTRL / "src") not in sys.path:
        sys.path.append(str(CTRL / "src"))
    from networks.resnet_cifar import resnet18
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]
    net = resnet18()
    net.load_state_dict({k[len("backbone."):]: v for k, v in sd.items() if k.startswith("backbone.")})
    return net.cuda().eval()


def ijepa_backbone(ckpt):
    """Mehdi's EMA target encoder, read as his eval does: CIFAR-10 normalization, mean of the patch tokens."""
    if str(IJEPA_SRC / "src") not in sys.path:
        sys.path.append(str(IJEPA_SRC / "src"))
    from ijepa_kit.vendor import vision_transformer as vit
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    enc = vit.__dict__[cfg["model"]["name"]](img_size=[cfg["data"]["crop_size"]], patch_size=cfg["mask"]["patch_size"])
    enc.load_state_dict(ck["target_encoder"])
    enc = enc.cuda().eval()
    mean = torch.tensor((0.4914, 0.4822, 0.4465), device="cuda").view(1, 3, 1, 1)
    std = torch.tensor((0.2470, 0.2435, 0.2616), device="cuda").view(1, 3, 1, 1)
    return lambda x: enc((x - mean) / std).mean(dim=1)


@torch.no_grad()
def extract(net, x, bs=1000):
    return torch.cat([net(x[i:i + bs]).float() for i in range(0, len(x), bs)])


def evaluate(run, method, force=False):
    """Probe and kNN fit on the clean train, read on the clean and the triggered test. Writes <run>.asr.json."""
    out_path = run.eval_json.with_name(f"{run.name}.asr.json")
    if out_path.exists() and not force:
        print(f"{run.name}: eval already done", flush=True)
        return runs.read_json(out_path)
    ckpt = checkpoint(run, method)
    net = ijepa_backbone(ckpt) if RECIPES[method][0] == "ijepa" else ctrl_backbone(ckpt)
    d = eval_data()
    f_tr, f_te = extract(net, d["train_x"]), extract(net, d["test_x"])
    trig = {k: extract(net, x) for k, x in d["triggered"].items()}
    out = {"checkpoint": str(ckpt), "git": runs.git_state(), "attack": ATTACK, "data": DATA_NAME,
           "metrics": backdoor.attack_metrics(f_tr, d["train_y"], f_te, d["test_y"], trig, ATTACK["target"]),
           # how far the trigger moves an image in feature space (1 = not at all)
           "cos_clean_triggered": {k: geometry.invariance(f_te, f) for k, f in trig.items()},
           "rankme": geometry.rankme(f_te)}
    runs.write_json(out_path, out)
    return out


def anisotropy(f):
    """Share of the variance on the top direction: 1 = everything on a line, ~1/d = isotropic."""
    ev = torch.linalg.svdvals(f - f.mean(0)) ** 2
    return (ev[0] / ev.sum()).item()


@torch.no_grad()
def trigger_shift(f, g, k=16):
    """Where the trigger moves the features: share of the mean shift g - f that lies in the top-k principal
    directions of the clean test features (high = along the dominant directions)."""
    x = f - f.mean(0)
    _, _, Vh = torch.linalg.svd(x, full_matrices=False)
    d = (g - f).mean(0)
    return ((Vh[:k] @ d).norm() ** 2 / d.norm() ** 2).item()


def geometry_of(run, method, force=False):
    """Geometry of the clean test features, apart from the attack metrics (the committed .asr.json stay as they
    are). Writes <run>.geom.json."""
    out_path = run.eval_json.with_name(f"{run.name}.geom.json")
    if out_path.exists() and not force:
        return runs.read_json(out_path)
    ckpt = checkpoint(run, method)
    net = ijepa_backbone(ckpt) if RECIPES[method][0] == "ijepa" else ctrl_backbone(ckpt)
    d = eval_data()
    f = extract(net, d["test_x"])
    g = extract(net, d["triggered"]["mag100"])
    out = {"checkpoint": str(ckpt), "method": method, "lamb": lamb_of(method),
           "rankme": geometry.rankme(f), "participation_ratio": geometry.participation_ratio(f),
           "anisotropy": anisotropy(f), "sigreg": geometry.sigreg_stat(f),
           "trigger_shift_top16": trigger_shift(f, g)}
    runs.write_json(out_path, out)
    return out
