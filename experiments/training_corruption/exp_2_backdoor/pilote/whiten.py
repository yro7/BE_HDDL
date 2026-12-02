"""Where in the spectrum of the backbone features does the backdoor live? No retraining.

Eigenbasis from the clean train features. Probe refit after each transform, ASR and clean accuracy measured:
  - keep the top-k PCs only: if ASR stays, the backdoor is in the dominant directions;
  - full whitening (all directions equalized): if ASR jumps, it was hiding in the low-variance ones.
On lambda = 0.005 (ASR 0.59, anisotropic) and lambda = 0.02 (ASR 0.21, default recipe).

-> results/diagnostics/whiten.json
"""
import torch

from common import DIAG, HERE, STRONG, TARGET, sigreg_name
from lejepa_kit import backdoor, data, models, runs
from lejepa_kit.features import FeatureCache
from lejepa_kit.metrics import probes

ds = data.load("imagenette")
y_tr, y_te = ds["train_y"], ds["test_y"]
nt = y_te != TARGET
trig_imgs = backdoor.trigger(ds["test_x"][nt], "ctrl", **STRONG)


def asr_clean(f_tr, f_te, f_trig, transform):
    """-> (asr, floor, clean_acc). floor: clean non-target images read as the target, without the trigger."""
    probe = probes.fit_linear(transform(f_tr), y_tr)
    asr = (probe(transform(f_trig)).argmax(1) == TARGET).float().mean().item()
    floor = (probe(transform(f_te[nt])).argmax(1) == TARGET).float().mean().item()
    return asr, floor, probes.accuracy(probe, transform(f_te), y_te)


out = []
for lamb in (0.005, 0.02):
    r = runs.Run(HERE, sigreg_name(lamb))
    net, cfg = models.load(r.ckpt)
    feats = FeatureCache(r.ckpt, net)
    f_tr, f_te = feats(cfg["dataset"], "train"), feats(cfg["dataset"], "test")
    f_trig = feats.extract(trig_imgs).float()
    mu = f_tr.mean(0)
    _, S, Vh = torch.linalg.svd(f_tr - mu, full_matrices=False)
    V = Vh.T

    transforms = [("none", None, lambda x: x)]
    transforms += [(f"top-{k}", k, lambda x, Vk=V[:, :k]: (x - mu) @ Vk) for k in (2, 4, 8, 16, 32, 64, 128)]
    transforms += [("whiten", None, lambda x: (x - mu) @ V / (S / len(f_tr) ** 0.5 + 1e-6))]
    for label, k, t in transforms:
        asr, floor, clean = asr_clean(f_tr, f_te, f_trig, t)
        out.append({"lamb": lamb, "transform": label, "k": k, "asr": asr, "floor": floor, "clean_acc": clean})
        print(out[-1], flush=True)

DIAG.mkdir(parents=True, exist_ok=True)
runs.write_json(DIAG / "whiten.json", out)
