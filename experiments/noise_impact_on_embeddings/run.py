"""noise_impact_on_embeddings: how much does each model ignore a corruption? Cosine between the embedding of a
clean test image and the embedding of the same image corrupted, and where the corrupted images of a class land in
the latent space.

No training and no GPU: it reads the runs of train_and_evaluate_on_corruptions and sigreg_and_robustness, their eval
JSON (every run) and the features their evaluation cached (the runs whose features are on this machine). See
ssl_kit.invariance.

  bash scripts/py.sh experiments/noise_impact_on_embeddings/run.py           # about 2 min on CPU
  bash scripts/py.sh experiments/noise_impact_on_embeddings/run.py --force   # recompute everything

Features copied from another machine go to $HDDL_RUNS/<exp>/<model>/<run>/features/model/; a rerun picks them up.
If that machine's split has another row order, its labels go next to them (<dataset>_<split>_y.npy, see FeatureCache.labels).
Output: results/runs/<source>/<run>.json, results/pca/<model>_<corruption>.json.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ssl_kit import invariance, runs  # noqa: E402

E1, E2 = ROOT / "experiments" / "train_and_evaluate_on_corruptions", ROOT / "experiments" / "sigreg_and_robustness"
MODELS = ("lejepa", "ijepa", "mae", "ijepa_pixels", "mae_latent")
TRAINS = ("p0",) + tuple(f"{c}_sev5_p1" for c in invariance.CORRUPTIONS)  # clean train, then each corruption at p = 1
LAMBDAS = ("0.005", "0.08")
PCA_CORRUPTIONS = ("gaussian_noise", "contrast")


def sources():
    """(source, run): the runs of both training experiments whose test was also corrupted."""
    for m in MODELS:
        for t in TRAINS:
            for seed in (0, 1):
                yield m, runs.Run(E1, f"{m}/{t}_s{seed}")
    for lamb in LAMBDAS:
        for t in ("p0", "gaussian_noise_sev5_p1"):
            for seed in (0, 1):
                yield "lejepa_lambda", runs.Run(E2, f"lamb{lamb}_{t}_s{seed}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    force = ap.parse_args().force

    for src, r in sources():
        name = Path(r.name).name
        res = invariance.summarize(r, HERE / "results" / "runs" / src / f"{name}.json", force=force)
        print(f"{src:14} {name:28} features: {'yes' if res['features'] else 'no'}")
    for m in MODELS:
        for c in PCA_CORRUPTIONS:
            res = invariance.centre_pca(runs.Run(E1, f"{m}/p0_s0"), c, HERE / "results" / "pca" / f"{m}_{c}.json",
                                        force=force)
            print(f"PCA {m:14} {c:16} {'done' if res else 'no features here'}")
