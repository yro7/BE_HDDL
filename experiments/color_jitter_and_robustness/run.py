"""LeJEPA without color jitter. Do its color augmentations set its robustness to contrast and fog?

The clean LeJEPA recipe of train_and_evaluate_on_corruptions (ResNet-18, Imagenette 128 px, 200 epochs, lambda
0.02) with only the share of training views that get color jitter changed: 0 instead of 0.8. Grayscale, blur,
solarization, crop and flip are unchanged, and so is the evaluation (its test loss keeps the default augment). The
reference with jitter is lejepa/p0_s<seed> of train_and_evaluate_on_corruptions.

  bash scripts/py.sh experiments/color_jitter_and_robustness/run.py --seed 0 1   # 2 runs, about 10 min each on an L40S
  bash scripts/py.sh experiments/color_jitter_and_robustness/table.py           # the README table

Output in results/runs/lejepa_nojitter/: p0_s<seed>.train.json, .log.jsonl, .eval.json.
Checkpoints and feature cache: $HDDL_RUNS/color_jitter_and_robustness/ (ephemeral).
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from ssl_kit import data, runs  # noqa: E402
from ssl_kit.evaluate import evaluate  # noqa: E402
from ssl_kit.pretrain import Config, pretrain  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, nargs="+", required=True)
    seeds = ap.parse_args().seed

    q = runs.Queue()
    for seed in seeds:
        name = f"lejepa_nojitter/p0_s{seed}"
        with q.job(name):
            r = runs.Run(HERE, name)
            cfg = Config(seed=seed, p_jitter=0)
            pretrain(cfg, data.load(cfg.dataset), r, extra={"p": 0})
            evaluate(r)
    q.finish()
