"""sigreg_and_robustness: the SIGReg weight lambda of LeJEPA. Does it set LeJEPA's robustness to a corrupted test?

The LeJEPA recipe of train_and_evaluate_on_corruptions (ResNet-18, Imagenette 128 px, 200 epochs) with only lambda
changed: 0.005 and 0.08, around the default 0.02 already trained there (its lejepa/p0_s<seed>). Two trains each:
the clean one, and the one with gaussian noise at severity 5 on every image (p = 1). Then the common evaluation,
corrupted test included.

  bash scripts/py.sh experiments/sigreg_and_robustness/run.py --seed 0 1   # 8 runs, about 22 min each on an L40S

Output in results/runs/: <run>.train.json, <run>.log.jsonl, <run>.eval.json.
Checkpoints and feature cache: $HDDL_RUNS/sigreg_and_robustness/ (ephemeral).
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from ssl_kit import corrupt, data, runs  # noqa: E402
from ssl_kit.evaluate import evaluate  # noqa: E402
from ssl_kit.pretrain import Config, pretrain  # noqa: E402

LAMBDAS = (0.005, 0.08)  # 0.02, the default, is train_and_evaluate_on_corruptions
DRAW_SEED = 0  # same corrupted images as train_and_evaluate_on_corruptions

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, nargs="+", required=True)
    seeds = ap.parse_args().seed

    q = runs.Queue()
    for seed in seeds:
        for train in ("gaussian_noise", None):  # the noisy train first
            for lamb in LAMBDAS:
                name = f"lamb{lamb:g}_" + (f"{train}_sev5_p1" if train else "p0") + f"_s{seed}"
                with q.job(name):
                    r = runs.Run(HERE, name)
                    cfg = Config(seed=seed, lamb=lamb)
                    ds = data.load(cfg.dataset)
                    extra = {"p": 0}
                    if train:
                        draw = corrupt.draw(len(ds["train_x"]), 1, [train], seed=DRAW_SEED, severities=[5])
                        ds["train_x"] = corrupt.apply(ds["train_x"], draw)
                        extra = {"corruption": train, "severity": 5, "p": 1, "draw_seed": DRAW_SEED}
                    pretrain(cfg, ds, r, extra=extra)
                    evaluate(r)
    q.finish()
