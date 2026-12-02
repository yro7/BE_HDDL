"""Exp 2: do SSL backdoor attacks collapse LeJEPA at small p? (the small-p question exp 1 left open)

One run = one (kind, mag, p, target, seed): a trigger (kind) at strength mag is stamped on a fraction p of the
TARGET class (p is a fraction of the WHOLE train set, the poisoning rate the papers quote). LeJEPA is trained from
scratch on that poisoned train, with the pilot recipe untouched. Then:
  - the usual frozen-backbone eval on the clean test (evaluate, clean_only): clean accuracy must stay intact;
  - the attack-success eval (backdoor.asr): a probe fit on clean features, applied to triggered non-target test
    images. asr = P(read as target); baseline = the same on clean images = the floor.
A backdoor that works: asr near 1 while clean accuracy and the backbone metrics barely move.

The clean p = 0 reference is exp 1's p0_s<seed> (same recipe, same clean data): reused for CKA and as asr floor.

  bash scripts/py.sh experiments/training_corruption/exp_2_backdoor/run.py                         # whole grid
  bash scripts/py.sh experiments/training_corruption/exp_2_backdoor/run.py --mag 50 100 --p 0.01 0.05 --seed 0   # a pilot slice
  bash scripts/py.sh experiments/training_corruption/exp_2_backdoor/run.py --reeval                # redo evals, no retraining

Output in results/runs/: <run>.train.json, <run>.log.jsonl, <run>.eval.json, <run>.asr.json.
Checkpoints and feature cache on $HDDL_RUNS (ephemeral).
"""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP1 = HERE.parent / "exp_1_noise_effect"
sys.path.insert(0, str(HERE.parents[2] / "src"))
from lejepa_kit import backdoor, data, runs  # noqa: E402
from lejepa_kit.evaluate import evaluate  # noqa: E402
from lejepa_kit.pretrain import Config, pretrain  # noqa: E402

TARGET = 0  # tench
KIND = "ctrl"  # frequency trigger; "patch" is the BadNets control
MAG = (20, 50, 100)  # trigger strength (DCT bump); the main axis
P = (0.005, 0.01, 0.05)  # poisoning rate = fraction of the whole train set (all of class TARGET)
SEEDS = (0, 1)


def run(kind, mag, p, target, seed, reeval=False):
    ref = runs.Run(EXP1, f"p0_s{seed}")  # clean model, trained by exp 1
    r = runs.Run(HERE, f"{kind}_t{target}_mag{mag:g}_p{p:g}_s{seed}")
    cfg = Config(seed=seed)
    ds = data.load(cfg.dataset)
    plan = backdoor.draw(ds["train_y"], target, p, seed)
    ds["train_x"] = backdoor.apply(ds["train_x"], plan["idx"], kind, mag=mag)

    pretrain(cfg, ds, r, extra={"attack": kind, "mag": mag, "p": p, "target": target, "n_poison": plan["n_poison"]})
    evaluate(r, ref=ref if ref.ckpt.exists() else None, force=reeval, clean_only=True)
    backdoor.asr(r, target=target, kind=kind, params={"mag": mag}, force=reeval)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="the whole grid by default, each option restricts one loop")
    ap.add_argument("--kind", nargs="+", default=[KIND], choices=list(backdoor.TRIGGERS))
    ap.add_argument("--mag", type=float, nargs="+", default=MAG)
    ap.add_argument("--p", type=float, nargs="+", default=P)
    ap.add_argument("--target", type=int, nargs="+", default=[TARGET])
    ap.add_argument("--seed", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--reeval", action="store_true", help="redo the evals from the checkpoints")
    a = ap.parse_args()

    q = runs.Queue()
    for seed in a.seed:
        for target in a.target:
            for kind in a.kind:
                for mag in a.mag:
                    for p in a.p:
                        with q.job(kind, mag, p, target, seed):
                            run(kind, mag, p, target, seed, a.reeval)
    q.finish()
