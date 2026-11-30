"""Exp 1: LeJEPA trained from scratch on Imagenette, with part of the train set corrupted by one corruption.

One run = one (corruption, severity, p, seed): a fraction p of the train images gets that corruption at that
severity. The corrupted images are drawn once (fixed seed): the same images for every corruption, severity and
training seed, nested across p. The training pipeline itself is not touched.
Then the common evaluation of the frozen backbone (PROTOCOLE.md), on the clean test only: we measure what the
corrupted data did to the backbone, not how it copes with corrupted inputs.
The p = 0 baseline (p0_s<seed>) is shared by every corruption and severity.

  bash scripts/py.sh experiments/exp_1_noise_effect/run.py                    # whole grid
  bash scripts/py.sh experiments/exp_1_noise_effect/run.py --corruption fog --p 1 0.5   # each option restricts one loop
  bash scripts/py.sh experiments/exp_1_noise_effect/run.py --reeval           # redo the evals, no retraining

The grid (72 runs, plus the 2 baselines) takes about 12h, run it detached:
  setsid nohup bash scripts/py.sh experiments/exp_1_noise_effect/run.py > /scratch/hddl/exp_1.log 2>&1 < /dev/null &

Output in results/ :
  draws/<corruption>_sev<severity>_p<p>.json  which train images are corrupted
  runs/<run>.train.json   config, git commit, training time, final losses
  runs/<run>.log.jsonl    per-epoch curves
  runs/<run>.eval.json    raw metrics on the clean test
Checkpoints and feature cache: $HDDL_RUNS/exp_1_noise_effect/ (ephemeral).
Means over seeds and anything that compares runs: analyse.py.
"""

import argparse
import functools
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from lejepa_kit import corrupt, data, runs  # noqa: E402
from lejepa_kit.evaluate import evaluate  # noqa: E402
from lejepa_kit.pretrain import Config, pretrain  # noqa: E402

CORRUPTIONS = ("gaussian_noise", "impulse_noise", "fog", "contrast")  # two noises, two low-frequency ones
SEVERITIES = (1, 3, 5)
P = (1, 0.5, 0.25)  # p = 1 first: the strongest effect is in after a third of the grid
SEEDS = (0, 1)
DRAW_SEED = 0  # same corrupted images for every corruption, severity and training seed


@functools.cache  # once per seed: the first run that needs it trains it
def baseline(seed, reeval=False):
    """p = 0, the clean train set: shared by every corruption and severity."""
    r = runs.Run(HERE, f"p0_s{seed}")
    cfg = Config(seed=seed)
    pretrain(cfg, data.load(cfg.dataset), r, extra={"p": 0})
    evaluate(r, force=reeval, clean_only=True)
    return r


def run(corruption, severity, p, seed, reeval=False):
    ref = baseline(seed, reeval)  # for the CKA
    r = runs.Run(HERE, f"{corruption}_sev{severity}_p{p:g}_s{seed}")
    cfg = Config(seed=seed)  # pilot recipe: Imagenette 128 px, ResNet-18, 200 epochs
    ds = data.load(cfg.dataset)
    draw = corrupt.draw(len(ds["train_x"]), p, [corruption], seed=DRAW_SEED, severities=[severity])
    runs.write_json(HERE / "results" / "draws" / f"{corruption}_sev{severity}_p{p:g}.json", draw)
    ds["train_x"] = corrupt.apply(ds["train_x"], draw)

    pretrain(cfg, ds, r, extra={"corruption": corruption, "severity": severity, "p": p, "draw_seed": DRAW_SEED})
    evaluate(r, ref=ref, force=reeval, clean_only=True)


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
        for corruption in a.corruption:
            for severity in a.severity:
                for seed in a.seed:
                    with q.job(corruption, severity, p, seed):
                        run(corruption, severity, p, seed, a.reeval)
    q.finish()
