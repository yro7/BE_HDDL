"""Exp 3: exp 1 with I-JEPA instead of LeJEPA. Same data, same corrupted images, same evaluation; only the model changes.

One run = one (corruption, severity, p, seed), as in exp 1: a fraction p of the train images gets that corruption at
that severity, drawn once with the same DRAW_SEED, so the corrupted images are those of the LeJEPA runs.
Unlike exp 1, every model is also evaluated on the 19 x 5 corrupted test sets (CE, Relative CE, mCE).
p = 0 is the clean baseline, shared by every corruption and severity: train it first.

  bash scripts/py.sh experiments/training_corruption/exp_3_ijepa_noise_effect/run.py --p 0                  # baselines
  bash scripts/py.sh experiments/training_corruption/exp_3_ijepa_noise_effect/run.py --corruption fog --p 1  # part of the grid
  bash scripts/py.sh experiments/training_corruption/exp_3_ijepa_noise_effect/run.py --reeval                # redo the evals

Output in results/runs/ as in exp 1. Checkpoints, feature cache and latent snapshots (latent/e<epoch>.pt, every
10 epochs): $HDDL_RUNS/exp_3_ijepa_noise_effect/<run>/.
"""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "src"))
from lejepa_kit import corrupt, data, runs  # noqa: E402
from lejepa_kit.evaluate import evaluate  # noqa: E402
from lejepa_kit.ijepa import Config, pretrain  # noqa: E402

# the grid of exp 1
CORRUPTIONS = ("gaussian_noise", "impulse_noise", "fog", "contrast")
SEVERITIES = (1, 3, 5)
P = (1, 0.5, 0.25)
SEEDS = (0, 1)
DRAW_SEED = 0


def baseline(seed, reeval=False):
    r = runs.Run(HERE, f"p0_s{seed}")
    cfg = Config(seed=seed)
    pretrain(cfg, data.load(cfg.dataset), r, extra={"p": 0})
    evaluate(r, force=reeval)
    return r


def run(corruption, severity, p, seed, reeval=False):
    r = runs.Run(HERE, f"{corruption}_sev{severity}_p{p:g}_s{seed}")
    cfg = Config(seed=seed)
    ds = data.load(cfg.dataset)
    draw = corrupt.draw(len(ds["train_x"]), p, [corruption], seed=DRAW_SEED, severities=[severity])
    ds["train_x"] = corrupt.apply(ds["train_x"], draw)
    pretrain(cfg, ds, r, extra={"corruption": corruption, "severity": severity, "p": p, "draw_seed": DRAW_SEED})
    ref = runs.Run(HERE, f"p0_s{seed}")  # for the CKA, if the baseline is there
    evaluate(r, ref=ref if ref.ckpt.exists() else None, force=reeval)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="the whole grid by default, each option restricts one loop")
    ap.add_argument("--p", type=float, nargs="+", default=P)
    ap.add_argument("--corruption", nargs="+", default=CORRUPTIONS, choices=corrupt.SEEN + corrupt.UNSEEN)
    ap.add_argument("--severity", type=int, nargs="+", default=SEVERITIES, choices=range(1, 6))
    ap.add_argument("--seed", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--reeval", action="store_true", help="redo the evals from the checkpoints")
    a = ap.parse_args()

    q = runs.Queue()
    for p in a.p:
        for seed in a.seed if p == 0 else ():
            with q.job("baseline", seed):
                baseline(seed, a.reeval)
        for corruption in a.corruption if p else ():
            for severity in a.severity:
                for seed in a.seed:
                    with q.job(corruption, severity, p, seed):
                        run(corruption, severity, p, seed, a.reeval)
    q.finish()
