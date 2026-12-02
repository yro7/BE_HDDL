"""Is ASR a function of the representation geometry? Control along the training axis, lambda fixed.

The e25 / e50 / e100 / e200 checkpoints of the default-recipe run (lambda = 0.02): an undertrained backbone is more
anisotropic at the same lambda. If ASR followed geometry alone, these points would fall on the lambda-sweep curve.

-> results/diagnostics/epochs.json
"""
from common import DIAG, HERE, STRONG, TARGET, anisotropy, sigreg_name
from lejepa_kit import backdoor, data, models, runs
from lejepa_kit.features import FeatureCache
from lejepa_kit.metrics import geometry, probes

ds = data.load("imagenette")
y_tr, y_te = ds["train_y"], ds["test_y"]
nt = y_te != TARGET
trig_imgs = backdoor.trigger(ds["test_x"][nt], "ctrl", **STRONG)
r = runs.Run(HERE, sigreg_name(0.02))

out = []
for epoch, ckpt in [(25, r.ckpt_at(25)), (50, r.ckpt_at(50)), (100, r.ckpt_at(100)), (200, r.ckpt)]:
    net, cfg = models.load(ckpt)
    feats = FeatureCache(ckpt, net)
    f_tr, f_te = feats(cfg["dataset"], "train"), feats(cfg["dataset"], "test")
    probe = probes.fit_linear(f_tr, y_tr)
    f_trig = feats.extract(trig_imgs).float()
    out.append({"epoch": epoch,
                "asr": (probe(f_trig).argmax(1) == TARGET).float().mean().item(),
                "floor": (probe(f_te[nt]).argmax(1) == TARGET).float().mean().item(),
                "clean_acc": probes.accuracy(probe, f_te, y_te),
                "rankme": geometry.rankme(f_te), "pr": geometry.participation_ratio(f_te),
                "aniso": anisotropy(f_te)})
    print(out[-1], flush=True)

DIAG.mkdir(parents=True, exist_ok=True)
runs.write_json(DIAG / "epochs.json", out)
