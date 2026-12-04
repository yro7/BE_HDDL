"""Pilot: LeJEPA in the conditions of Mehdi's I-JEPA runs (origin/ijepa, configs/e100*.yaml).

Same data (CIFAR-10, 32 px), same backbone (ViT-S), same epochs (100), same noisy train (gaussian noise s5,
CIFAR-10-C sigma, p = 1, frozen), same test (official CIFAR-10-C). What stays LeJEPA: the objective, its views
(V = 4, GPUAugment) and SIGReg (lambda = 0.02).

  setsid nohup bash scripts/py.sh experiments/pilote_ijepa_vs_lejepa/run.py > /scratch/hddl/pilote_ijepa.log 2>&1 < /dev/null &

Results: results/runs/ (training) and results/c10c/ (evaluation), checkpoints in $HDDL_RUNS/pilote_ijepa_vs_lejepa/.
"""

import argparse

from common import HERE, NOISE_SEED, SIGMA_S5, evaluate_c10c, grad_checkpointing, noisy_subset, noisy_train
from lejepa_kit import data, runs
from lejepa_kit.pretrain import Config, pretrain

SAVE = (5, 10, 25, 50)  # early checkpoints reach down to I-JEPA's clean accuracy: the effective-robustness line


def config(seed, patch, epochs):
    # lr / wd: the pilot's ViT-S on CIFAR-10 (exp_0_pilote, 0.913 linear), 2e-3 collapses a ViT-S
    return Config(dataset="cifar10", arch="vit_small", patch=patch, res=32, epochs=epochs, lr=5e-4, wd=0.05,
                  seed=seed, save_epochs=SAVE)


def run(p, seed, patch, epochs, reeval=False):
    r = runs.Run(HERE, f"vits{patch}_e{epochs}_p{p:g}_s{seed}")
    ds = data.load("cifar10")
    if p:
        ds["train_x"] = noisy_train(p)  # nested in p, the same images as the I-JEPA runs
    pretrain(config(seed, patch, epochs), ds, r,
             extra={"p": p, "corruption": "gaussian_noise" if p else None, "sigma": SIGMA_S5 if p else None,
                    "noise_seed": NOISE_SEED if p else None, "n_noisy": len(noisy_subset(p)) if p else 0})
    evaluate_c10c(r, force=reeval)
    for e in SAVE if p == 0 else ():  # the line only needs the clean runs
        evaluate_c10c(r.at(e), force=reeval)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", type=float, nargs="+", default=[0, 1])
    ap.add_argument("--seed", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--patch", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--reeval", action="store_true")
    a = ap.parse_args()
    if a.grad_ckpt:
        grad_checkpointing()
    q = runs.Queue()
    for seed in a.seed:  # one (p = 0, p = 1) pair per seed: the first pair already answers
        for p in a.p:
            with q.job(p, seed):
                run(p, seed, a.patch, a.epochs, a.reeval)
    q.finish()
