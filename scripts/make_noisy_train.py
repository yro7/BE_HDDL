"""Écrit une copie corrompue du train CIFAR-10 dans $HDDL_SCRATCH/data/cifar10_<corruption>_s<sévérité>_seed<seed>[_p<p>]/.

x_train corrompu, y_train, x_test et y_test propres copiés, meta.json (corruption, sévérité, seed, p, images corrompues).
Usage : bash scripts/py.sh scripts/make_noisy_train.py --corruption gaussian_noise --severity 5 --seed 0 [--p 1.0]
"""
import argparse

import numpy as np

from ijepa_kit import data as D
from ijepa_kit.corrupt import CORRUPTIONS, PARAMS, corrupt_images
from ijepa_kit.runs import write_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corruption", default="gaussian_noise", choices=sorted(CORRUPTIONS))
    ap.add_argument("--severity", type=int, required=True, choices=[1, 2, 3, 4, 5])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--p", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    name = f"cifar10_{args.corruption}_s{args.severity}_seed{args.seed}" + (f"_p{args.p:g}" if args.p < 1.0 else "")
    out = D.data_root() / name
    out.mkdir(parents=True, exist_ok=True)
    d = D.load_cifar10()
    x, idx = corrupt_images(d["x_train"], args.corruption, args.severity, args.seed, args.p, args.workers)
    np.save(out / "x_train.npy", x)
    for k in ("y_train", "x_test", "y_test"):
        np.save(out / f"{k}.npy", d[k])
    write_json(out / "meta.json", {"source": "cifar10", "corruption": args.corruption, "severity": args.severity,
                                   "param": PARAMS[args.corruption][args.severity - 1], "seed": args.seed,
                                   "p": args.p, "n_corrupted": len(idx), "corrupted_idx": idx.tolist()})
    print(out, "images corrompues", len(idx))


if __name__ == "__main__":
    main()
