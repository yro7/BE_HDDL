"""Common evaluation of a frozen backbone (README, evaluation protocol): one checkpoint in, one JSON of raw metrics out.

Probe and kNN are fitted on the clean train only, then applied to the clean test and to every corrupted test set
(unless clean_only). Seen and unseen corruptions are listed apart.
Anything that compares runs (mCE, means over seeds) is left to the analysis.
"""

import torch

from . import corrupt, data, models, runs
from .features import FeatureCache
from .metrics import geometry, probes
from .pretrain import test_loss


def evaluate(run, ref=None, force=False, clean_only=False):
    """Writes run.eval_json and returns it. ref: another Run (the p = 0 baseline) for a CKA on the clean test.

    clean_only: skip the 19 x 5 corrupted test sets, when the question is the backbone, not its robustness.
    """
    if run.eval_json.exists() and not force:
        print(f"{run.name}: eval already done", flush=True)
        return runs.read_json(run.eval_json)
    if run.train_json.exists() and runs.read_json(run.train_json).get("diverged"):
        print(f"{run.name}: diverged, no eval", flush=True)
        return None
    if not run.ckpt.exists():
        raise FileNotFoundError(f"{run.ckpt} missing (/scratch wiped?). Delete {run.train_json} to retrain.")

    net, cfg = models.load(run.ckpt)
    ds = data.load(cfg["dataset"])
    feats = FeatureCache(run.ckpt, net)
    y_tr, y = ds["train_y"], ds["test_y"]
    f_tr, f = feats(cfg["dataset"], "train"), feats(cfg["dataset"], "test")
    probe = probes.fit_linear(f_tr, y_tr)

    def task(g):
        return {"linear": probes.accuracy(probe, g, y), "knn": probes.knn(f_tr, y_tr, g, y)}

    shuffled = f[torch.randperm(len(f), generator=torch.Generator().manual_seed(0)).to(f.device)]
    own_loss = test_loss(net, ds["test_x"], cfg) if cfg.get("method", "lejepa") == "lejepa" else {}
    clean = task(f) | own_loss | {
        "rankme": geometry.rankme(f),
        "participation_ratio": geometry.participation_ratio(f),
        "sigreg": geometry.sigreg_stat(f),
        "silhouette": geometry.silhouette(f, y),
        # cos between unrelated images: ResNet features are non-negative, so invariance never goes near 0
        "invariance_floor": geometry.invariance(f, shuffled),
    }
    if ref is not None and ref.ckpt.exists():
        clean["cka_vs_ref"] = geometry.cka(f, FeatureCache(ref.ckpt)(cfg["dataset"], "test"))

    out = {"git": runs.git_state(), "checkpoint": str(run.ckpt), "ref": str(ref.ckpt) if ref else None,
           "probe": probes.RECIPE, "clean": clean}
    if not clean_only:
        corrupted = {}
        for c in corrupt.SEEN + corrupt.UNSEEN:
            corrupted[c] = {}
            for s in range(1, 6):
                g = feats(cfg["dataset"], "test", corruption=c, severity=s)
                corrupted[c][str(s)] = task(g) | {
                    "invariance": geometry.invariance(f, g),
                    "sigreg": geometry.sigreg_stat(g),
                    "cka_vs_clean": geometry.cka(f, g),
                }
        out |= {"seen": list(corrupt.SEEN), "unseen": list(corrupt.UNSEEN), "test_seed": corrupt.TEST_SEED,
                "corrupted": corrupted}
    runs.write_json(run.eval_json, out)
    return out
