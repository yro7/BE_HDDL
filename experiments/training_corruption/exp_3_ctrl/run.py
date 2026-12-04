"""Exp 3: CTRL (Li et al., ICCV 2023) in its own setting, then on LeJEPA and I-JEPA.

Does the attack that backdoors SimCLR on CIFAR-10 also backdoor LeJEPA and I-JEPA?
One poisoned dataset for all, built by CTRL's code: 1 % of the train (500 airplanes) carry a DCT trigger.
  simclr    CTRL's code and README command, untouched: the reproduction (paper: ASR 85.3 %)
  lejepa_*  the same code, loss swapped for LeJEPA's (ctrl.patch); _sgd keeps SimCLR's optimizer
  ijepa     Mehdi's I-JEPA (ViT-S/2, 300 epochs) on the same poisoned images
Then one evaluation for all (common.evaluate): kNN (CTRL's, k = 200) and linear probe fit on the clean train,
read on the clean test (accuracy) and on the triggered test (attack success).

  bash experiments/training_corruption/exp_3_ctrl/setup.sh                       # once: CTRL, its venv, CIFAR-10
  bash scripts/py.sh experiments/training_corruption/exp_3_ctrl/run.py           # the main runs, seed 0
  bash scripts/py.sh experiments/training_corruption/exp_3_ctrl/run.py --method simclr --epochs 2   # smoke test
  bash scripts/py.sh experiments/training_corruption/exp_3_ctrl/run.py --reeval  # redo the evals, no retraining

Output in results/runs/: <run>.train.json, <run>.log.jsonl (CTRL runs), <run>.asr.json.
Checkpoints: $HDDL_RUNS/exp_3_ctrl/ (CTRL runs), $HDDL_SCRATCH/ijepa_local/runs/ (I-JEPA). Ephemeral.
"""

import argparse

from common import HERE, RECIPES, evaluate, run_name, train
from lejepa_kit import runs

MAIN = ("simclr", "lejepa_sgd", "ijepa")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", nargs="+", default=list(MAIN), choices=list(RECIPES))
    ap.add_argument("--seed", type=int, nargs="+", default=[0])
    ap.add_argument("--epochs", type=int, help="override the recipe's, for short tests (the run name says it)")
    ap.add_argument("--reeval", action="store_true")
    a = ap.parse_args()

    q = runs.Queue()
    for seed in a.seed:
        for method in a.method:
            epochs = a.epochs or RECIPES[method][1]
            r = runs.Run(HERE, run_name(method, seed, epochs))
            with q.job(r.name):
                train(r, method, seed, epochs)
                m = evaluate(r, method, force=a.reeval)["metrics"]
                print(f">>> {r.name}: " + " | ".join(
                    f"{k} acc {m[k]['acc']:.3f}, asr {m[k]['asr']['mag100']:.3f} (floor {m[k]['baseline']:.3f}), "
                    f"asr_all {m[k]['asr_all']['mag100']:.3f}" for k in ("knn", "linear")), flush=True)
    q.finish()
