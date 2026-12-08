"""Seeing a corruption or having views that differ by it? LeJEPA without color jitter, on a frozen contrast train set.

The missing cell of a 2 x 2, {color jitter, none} x {clean train, frozen contrast}. The other three exist:
  jitter, clean            train_and_evaluate_on_corruptions  lejepa/p0_s<seed>
  jitter, frozen contrast  train_and_evaluate_on_corruptions  lejepa/contrast_sev5_p0.5_s<seed>
  no jitter, clean         color_jitter_and_robustness        lejepa_nojitter/p0_s<seed>
Frozen: half of the train images get ImageNet-C contrast at severity 5 once, before training, so every view of an
image shares that contrast. Same corrupted images as the jitter cell (DRAW_SEED); only p_jitter changes (0, not 0.8).

  bash scripts/py.sh annexes/exp_5_exposure_vs_views/run.py --seed 0 1   # 2 runs, about 10 min each on an L40S
  bash scripts/py.sh annexes/exp_5_exposure_vs_views/table.py           # the README table

Output in results/runs/lejepa_nojitter/: contrast_sev5_p0.5_s<seed>.train.json, .log.jsonl, .eval.json.
Checkpoints and feature cache: $HDDL_RUNS/exp_5_exposure_vs_views/ (ephemeral).
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ssl_kit import corrupt, data, runs  # noqa: E402
from ssl_kit.evaluate import evaluate  # noqa: E402
from ssl_kit.pretrain import Config, pretrain  # noqa: E402

CORRUPTION, SEVERITY, P = "contrast", 5, 0.5  # the jitter cell it mirrors; p < 1 keeps clean images in the train
DRAW_SEED = 0  # as train_and_evaluate_on_corruptions: the same corrupted images
NOJITTER = ROOT / "experiments" / "color_jitter_and_robustness"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, nargs="+", default=[0, 1])
    seeds = ap.parse_args().seed

    q = runs.Queue()
    for seed in seeds:
        name = f"lejepa_nojitter/{CORRUPTION}_sev{SEVERITY}_p{P:g}_s{seed}"
        with q.job(name):
            r = runs.Run(HERE, name)
            cfg = Config(seed=seed, p_jitter=0)
            ds = data.load(cfg.dataset)
            draw = corrupt.draw(len(ds["train_x"]), P, [CORRUPTION], seed=DRAW_SEED, severities=[SEVERITY])
            ds["train_x"] = corrupt.apply(ds["train_x"], draw)
            extra = {"corruption": CORRUPTION, "severity": SEVERITY, "p": P, "draw_seed": DRAW_SEED}
            pretrain(cfg, ds, r, extra=extra)
            ref = runs.Run(NOJITTER, f"lejepa_nojitter/p0_s{seed}")  # CKA against the clean no-jitter model
            evaluate(r, ref=ref if ref.ckpt.exists() else None)
    q.finish()
