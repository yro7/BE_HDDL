"""Exp 6: exp 4 with an MAE that predicts embeddings instead of pixels. The mirror of exp 5.

Exp 5 keeps I-JEPA's recipe and swaps its target for pixels; here MAE's recipe is kept and its target swapped for
I-JEPA's: same code, masking, crop, decoder, schedules, loss and evaluated encoder as exp 4, but the decoder regresses
the LayerNorm of the patch tokens of an EMA copy of the encoder (mae.Config.target = "latent").
If the two swaps move the robustness the same way, the effect of the target does not depend on the recipe.

The grid is the one of exp 5: the clean baseline and the 4 corruptions at p = 1, severity 5, 2 seeds, each model
evaluated on the 19 x 5 corrupted test sets. Run names as in exp 3, 4 and 5, to pair them.

  bash scripts/py.sh experiments/exp_6_mae_latent_target/run.py                                     # the 10 runs
  bash scripts/py.sh experiments/exp_6_mae_latent_target/run.py --p 0                               # baselines
  bash scripts/py.sh experiments/exp_6_mae_latent_target/run.py --reeval                            # redo the evals

Output in results/runs/ as in exp 4. Checkpoints, feature cache and latent snapshots (latent/e<epoch>.pt, every
10 epochs): $HDDL_RUNS/exp_6_mae_latent_target/<run>/.
"""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from ssl_kit import corrupt, data, runs  # noqa: E402
from ssl_kit.evaluate import evaluate  # noqa: E402
from ssl_kit.mae import Config, pretrain  # noqa: E402

# the grid of exp 5, in the order that answers first: baselines (robustness at test), then the noise
CORRUPTIONS = ("gaussian_noise", "impulse_noise", "fog", "contrast")
SEVERITIES = (5,)
P = (0, 1)
SEEDS = (0, 1)
DRAW_SEED = 0
TARGET = "latent"


def baseline(seed, reeval=False):
    r = runs.Run(HERE, f"p0_s{seed}")
    cfg = Config(seed=seed, target=TARGET)
    pretrain(cfg, data.load(cfg.dataset), r, extra={"p": 0})
    evaluate(r, force=reeval)
    return r


def run(corruption, severity, p, seed, reeval=False):
    r = runs.Run(HERE, f"{corruption}_sev{severity}_p{p:g}_s{seed}")
    cfg = Config(seed=seed, target=TARGET)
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
