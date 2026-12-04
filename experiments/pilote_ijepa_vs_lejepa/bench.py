"""Throughput check before planning: LeJEPA ViT-S on CIFAR-10 at a given patch size, a few epochs on a subset.

  bash scripts/py.sh experiments/pilote_ijepa_vs_lejepa/bench.py --patch 2
"""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from common import grad_checkpointing  # noqa: E402
from lejepa_kit import data, runs  # noqa: E402
from lejepa_kit.pretrain import Config, pretrain  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch", type=int, nargs="+", default=[2])
    ap.add_argument("--n", type=int, default=12800)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--grad-ckpt", action="store_true")
    a = ap.parse_args()
    if a.grad_ckpt:
        grad_checkpointing()
    ds = data.load("cifar10")
    ds["train_x"], ds["train_y"] = ds["train_x"][:a.n], ds["train_y"][:a.n]
    for patch in a.patch:
        cfg = Config(dataset="cifar10", arch="vit_small", patch=patch, res=32, epochs=a.epochs,
                     lr=5e-4, wd=0.05, eval_every=1000, save_epochs=())
        pretrain(cfg, ds, runs.Run(HERE, f"bench_p{patch}_n{a.n}" + ("_ckpt" if a.grad_ckpt else "")))
