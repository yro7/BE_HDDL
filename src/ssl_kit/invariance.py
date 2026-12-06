"""How much a model ignores a corruption: the embedding of a clean image against the embedding of the same image
corrupted. Built only from results already there; nothing is trained, and features are never extracted here.

- from the eval JSON of a run (every run): the paired cosine `invariance`, its floor `invariance_floor` (two unrelated
  clean images), the accuracies
- from the features evaluate cached (when they are on this machine): centred cosine, retrieval top-1, nearest class
  centre, and the 2-D PCA of the class centres

Raw cosines do not compare across backbones: every embedding shares one direction, worth a cosine of 0.36 between two
unrelated images on the ResNet and up to 0.80 on a ViT. Hence two corrected versions:
- normalized = (cos - floor) / (1 - floor): 0 = as close as two unrelated clean images, 1 = identical
- centred: the clean train mean removed before the cosine (geometry.centred_invariance)
"""

import numpy as np
import torch
import torch.nn.functional as F

from . import data, runs
from .features import FeatureCache
from .metrics import geometry

CORRUPTIONS = ("gaussian_noise", "impulse_noise", "fog", "contrast")  # the exp 1 grid: the feature metrics only
SEVERITIES = range(1, 6)


def normalized(cos, floor):
    return (cos - floor) / (1 - floor)


def labels(dataset, split):
    return torch.from_numpy(np.load(data.DATA / dataset / f"{split}_y.npy")).long()


def from_eval(e):
    """{corruption: {severity: ...}} from an eval JSON: raw and normalized cosine, retention (linear probe, kNN)."""
    cl = e["clean"]
    return {c: {s: {"cos": d["invariance"], "cos_norm": normalized(d["invariance"], cl["invariance_floor"]),
                    "retention": d["linear"] / cl["linear"], "retention_knn": d["knn"] / cl["knn"]}
                for s, d in by_sev.items()}
            for c, by_sev in e["corrupted"].items()}


def from_features(cache, dataset, corruptions=CORRUPTIONS, severities=SEVERITIES):
    """(clean, {corruption: {severity: ...}}) from the cached features, on CPU; None if one file is missing."""
    get = [cache.cached(dataset, split, device="cpu") for split in ("train", "test")]
    corr = {(c, s): cache.cached(dataset, "test", c, s, device="cpu") for c in corruptions for s in severities}
    if any(x is None for x in get + list(corr.values())):
        return None
    (ftr, f), ytr, y = get, labels(dataset, "train"), labels(dataset, "test")
    mu = ftr.mean(0)
    centres = geometry.class_centres(ftr, ytr, mu)
    perm = torch.randperm(len(f), generator=torch.Generator().manual_seed(0))  # the floor pairs of evaluate
    clean = {"centred_floor": geometry.centred_invariance(f, f[perm], mu),
             "centre_accuracy": geometry.centre_accuracy(f, y, centres, mu)}
    out = {}
    for (c, s), g in corr.items():
        out.setdefault(c, {})[str(s)] = {
            "centred": geometry.centred_invariance(f, g, mu),
            "centred_shift_removed": geometry.centred_invariance(f, g, mu, g.mean(0)),
            "top1": geometry.retrieval_top1(f, g, mu),
            "centre_accuracy": geometry.centre_accuracy(g, y, centres, mu),
            "centre_accuracy_shift_removed": geometry.centre_accuracy(g, y, centres, g.mean(0)),
        }
    return clean, out


def summarize(run, out, dataset="imagenette", force=False):
    """Writes out (JSON) for one run: the eval part always, the feature part when the features are here.

    Skip if done, unless force, or unless the features have arrived since (copied from another machine).
    """
    if out.exists() and not force:
        old = runs.read_json(out)
        if old["features"] is not None or FeatureCache(run.ckpt).cached(dataset, "test", device="cpu") is None:
            return old
    e = runs.read_json(run.eval_json)
    cl = e["clean"]
    res = {"git": runs.git_state(), "eval": str(run.eval_json.relative_to(runs.ROOT)), "features": None,
           "clean": {k: cl[k] for k in ("linear", "knn", "invariance_floor")}, "corrupted": from_eval(e)}
    feat = from_features(FeatureCache(run.ckpt), dataset)
    if feat is not None:
        res["features"] = str(FeatureCache(run.ckpt).dir)
        res["clean"] |= feat[0]
        for c, by_sev in feat[1].items():
            for s, d in by_sev.items():
                res["corrupted"][c][s] |= d
    runs.write_json(out, res)
    return res


def centre_pca(run, corruption, out, severities=(1, 3, 5), n=1000, seed=0, dataset="imagenette", force=False):
    """2-D PCA of the 10 clean train class centres, and a fixed subset of n test images, clean and corrupted, projected
    on it with the same map. Its two axes are those along which the class centres spread the most, so each class keeps
    a region; a plain PCA of the images follows outliers and mixes the classes.

    Also, per class, the share of all its test images whose nearest class centre is right (full space, not the plane).
    None if a feature file is missing.
    """
    from sklearn.decomposition import PCA

    if out.exists() and not force:
        return runs.read_json(out)
    cache = FeatureCache(run.ckpt)
    feats = {s: cache.cached(dataset, "test", corruption, s, device="cpu") for s in severities}
    ftr, f = cache.cached(dataset, "train", device="cpu"), cache.cached(dataset, "test", device="cpu")
    if ftr is None or f is None or any(g is None for g in feats.values()):
        return None
    ytr, y = labels(dataset, "train"), labels(dataset, "test")
    mu = ftr.mean(0)
    centres = geometry.class_centres(ftr, ytr, mu)
    pca = PCA(2, random_state=0).fit(centres.numpy())
    idx = data.subset(dataset, "test", n, seed)

    def view(g):
        u = F.normalize(g - mu, dim=1)
        right = ((u @ centres.T).argmax(1) == y).float()
        return {"xy": np.round(pca.transform(u[idx].numpy()).astype(np.float64), 4).tolist(),
                "found": [round(right[y == k].mean().item(), 4) for k in range(len(centres))]}

    res = {"git": runs.git_state(), "run": run.name, "checkpoint": str(run.ckpt), "corruption": corruption,
           "n": n, "seed": seed, "fit": "PCA of the 10 clean train class centres (unit, centred on the train mean)",
           "idx": idx.tolist(), "y": y[idx].tolist(), "clean": view(f),
           "corrupted": {str(s): view(g) for s, g in feats.items()}}
    runs.write_json(out, res)
    return res
