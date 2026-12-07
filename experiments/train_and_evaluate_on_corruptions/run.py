"""train_and_evaluate_on_corruptions: self-supervised pretraining from scratch on Imagenette, with part of the train
set corrupted.

The same loop for every model; --model picks the pretraining:
  lejepa        LeJEPA, ResNet-18, the pilot recipe (ssl_kit.pretrain)
  ijepa         I-JEPA, ViT-S/8, Meta's recipe (ssl_kit.ijepa)
  mae           MAE, ViT-S/8, Meta's recipe (ssl_kit.mae)
  ijepa_pixels  I-JEPA whose predictor regresses normalized pixels, MAE's target: the control of the MAE / I-JEPA gap
  mae_latent    MAE whose decoder regresses the tokens of an EMA encoder, I-JEPA's target: the mirror control

One run = one (model, corruption, severity, p, seed): a fraction p of the train images gets that corruption at that
severity. The corrupted images are drawn once (DRAW_SEED): the same images for every model, corruption, severity and
training seed, nested across p. The training pipeline itself is not touched. p = 0 is the clean baseline, shared by
every corruption and severity, trained first. Then the common evaluation of the frozen backbone (README, evaluation
protocol): the clean test and the 19 x 5 corrupted test sets.

Grid: the three methods run 4 corruptions x severities 1, 3, 5 x p 0.25, 0.5, 1 x 2 seeds (72 runs, plus 2 baselines);
the two controls only the runs of the main figure, severity 5 and p = 1 (8 runs, plus 2 baselines).

  bash scripts/py.sh experiments/train_and_evaluate_on_corruptions/run.py --model mae                     # the model's grid
  bash scripts/py.sh experiments/train_and_evaluate_on_corruptions/run.py --model mae ijepa --p 0         # baselines only
  bash scripts/py.sh experiments/train_and_evaluate_on_corruptions/run.py --model ijepa --corruption fog --p 1   # each option restricts one loop
  bash scripts/py.sh experiments/train_and_evaluate_on_corruptions/run.py --model lejepa --reeval          # redo the evals, no retraining

One run takes about 10 min for LeJEPA on an L40S, 25 to 30 min for the ViTs on an H100. Run it detached:
  setsid nohup bash scripts/py.sh experiments/train_and_evaluate_on_corruptions/run.py --model mae > /scratch/hddl/train_and_evaluate_mae.log 2>&1 < /dev/null &

Output in results/runs/<model>/ (the draws are not saved: corrupt.draw gives them back from DRAW_SEED, a test pins them):
  <run>.train.json   config, git commit, training time, final losses
  <run>.log.jsonl    per-epoch curves
  <run>.eval.json    raw metrics on the clean and corrupted tests
Checkpoints, feature cache and, for the ViTs, latent snapshots every 10 epochs:
$HDDL_RUNS/train_and_evaluate_on_corruptions/<model>/<run>/ (ephemeral).
"""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from ssl_kit import corrupt, data, ijepa, mae, runs  # noqa: E402
from ssl_kit import pretrain as lejepa  # noqa: E402
from ssl_kit.evaluate import evaluate  # noqa: E402

# model -> (kit module, with Config and pretrain; Config fields that differ from the module's recipe)
MODELS = {
    "lejepa": (lejepa, {}),
    "ijepa": (ijepa, {}),
    "mae": (mae, {}),
    "ijepa_pixels": (ijepa, {"target": "pixels"}),
    "mae_latent": (mae, {"target": "latent"}),
}
CONTROLS = ("ijepa_pixels", "mae_latent")  # the grid of the main figure only

CORRUPTIONS = ("gaussian_noise", "impulse_noise", "fog", "contrast")  # two noises, two low-frequency ones
SEVERITIES = (1, 3, 5)
P = (0, 1, 0.5, 0.25)  # baselines first, then p = 1: the strongest effect is in after a third of the grid
SEEDS = (0, 1)
DRAW_SEED = 0  # same corrupted images for every model, corruption, severity and training seed


def name(model, corruption=None, severity=None, p=0, seed=0):
    """Run name, as written in results/runs/: <model>/p0_s<seed> or <model>/<corruption>_sev<s>_p<p>_s<seed>."""
    return f"{model}/" + (f"p0_s{seed}" if p == 0 else f"{corruption}_sev{severity}_p{p:g}_s{seed}")


def config(model, seed):
    kit, fields = MODELS[model]
    return kit.Config(seed=seed, **fields)


def baseline(model, seed, reeval=False):
    """p = 0, the clean train set: shared by every corruption and severity."""
    r = runs.Run(HERE, name(model, seed=seed))
    cfg = config(model, seed)
    MODELS[model][0].pretrain(cfg, data.load(cfg.dataset), r, extra={"p": 0})
    evaluate(r, force=reeval)


def run(model, corruption, severity, p, seed, reeval=False):
    r = runs.Run(HERE, name(model, corruption, severity, p, seed))
    cfg = config(model, seed)
    ds = data.load(cfg.dataset)
    draw = corrupt.draw(len(ds["train_x"]), p, [corruption], seed=DRAW_SEED, severities=[severity])
    ds["train_x"] = corrupt.apply(ds["train_x"], draw)
    extra = {"corruption": corruption, "severity": severity, "p": p, "draw_seed": DRAW_SEED}
    MODELS[model][0].pretrain(cfg, ds, r, extra=extra)
    ref = runs.Run(HERE, name(model, seed=seed))  # for the CKA, if the baseline is there
    evaluate(r, ref=ref if ref.ckpt.exists() else None, force=reeval)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="the model's whole grid by default, each option restricts one loop")
    ap.add_argument("--model", nargs="+", required=True, choices=MODELS)
    ap.add_argument("--p", type=float, nargs="+", help=f"default {P}, (0, 1) for the controls")
    ap.add_argument("--corruption", nargs="+", default=CORRUPTIONS, choices=corrupt.SEEN + corrupt.UNSEEN)
    ap.add_argument("--severity", type=int, nargs="+", choices=range(1, 6),
                    help=f"default {SEVERITIES}, (5,) for the controls")
    ap.add_argument("--seed", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--reeval", action="store_true", help="redo the evals from the checkpoints")
    a = ap.parse_args()

    q = runs.Queue()
    for model in a.model:
        control = model in CONTROLS
        for p in a.p or ((0, 1) if control else P):
            for seed in a.seed if p == 0 else ():
                with q.job(model, "baseline", seed):
                    baseline(model, seed, a.reeval)
            for corruption in a.corruption if p else ():
                for severity in a.severity or ((5,) if control else SEVERITIES):
                    for seed in a.seed:
                        with q.job(model, corruption, severity, p, seed):
                            run(model, corruption, severity, p, seed, a.reeval)
    q.finish()
