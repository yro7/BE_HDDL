"""Exp 2: the unchanged LeJEPA recipe, trained on the clean train, tested on corrupted images.

The LeJEPA reference on corrupted test images:
- how robust the baseline is to corrupted inputs, corruption by corruption (19 corruptions x 5 severities)
- the run-to-run noise: how much the CE moves when only the seed changes. Later comparisons have to beat it
- the effective-robustness line (Taori et al. 2020, EVALUATION.md 4.2): the intermediate checkpoints are models
  of increasing clean accuracy, with no intervention. A later change only "makes robust" if it lands above that line

Nothing is corrupted at training time. The probe and the kNN are fit on the clean train only (README, evaluation protocol), so any
drop on the corrupted test comes from the backbone.

  bash scripts/py.sh experiments/exp_2_lejepa_clean_train_5_seeds/run.py              # every seed
  bash scripts/py.sh experiments/exp_2_lejepa_clean_train_5_seeds/run.py --seed 0 1   # some seeds
  bash scripts/py.sh experiments/exp_2_lejepa_clean_train_5_seeds/run.py --reeval     # redo the evals, no retraining

Output in results/runs/:
  <run>.train.json, <run>.log.jsonl   as in every experiment
  <run>.eval.json                     clean test + the 19 x 5 corrupted test sets
  <run>_e<epoch>.eval.json            the same, for the intermediate checkpoints
Checkpoints and feature cache: $HDDL_RUNS/exp_2_lejepa_clean_train_5_seeds/ (ephemeral).
"""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from ssl_kit import data, runs  # noqa: E402
from ssl_kit.evaluate import evaluate  # noqa: E402
from ssl_kit.pretrain import Config, pretrain  # noqa: E402

SEEDS = (0, 1, 2, 3, 4)  # the seed-to-seed spread of the CE is the noise floor of every comparison
EPOCHS = Config().save_epochs  # intermediate checkpoints kept by pretrain: the effective-robustness line


def run(seed, reeval=False):
    r = runs.Run(HERE, f"s{seed}")
    cfg = Config(seed=seed)  # pilot recipe: Imagenette 128 px, ResNet-18, 200 epochs, lambda 0.02
    pretrain(cfg, data.load(cfg.dataset), r)
    ref = runs.Run(HERE, "s0") if seed else None  # CKA between two clean seeds: the yardstick for later CKAs
    evaluate(r, ref=ref, force=reeval)
    for epoch in EPOCHS:
        evaluate(r.at(epoch), force=reeval)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="every seed by default")
    ap.add_argument("--seed", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--reeval", action="store_true", help="redo the evals from the checkpoints")
    a = ap.parse_args()

    q = runs.Queue()
    for seed in sorted(a.seed):  # s0 first: it is the CKA reference of the others
        with q.job(seed):
            run(seed, a.reeval)
    q.finish()
