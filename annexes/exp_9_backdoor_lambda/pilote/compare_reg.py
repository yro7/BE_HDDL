"""SIGReg vs VICReg on the same poisoned data: ASR against representation health and gaussianity.

For each model, on the clean test set:
  asr / floor / clean_acc / knn_asr   from the run's .asr.json
  rankme, pr, aniso                   backbone features (what the probe reads)
  ng16                                Epps-Pulley statistic of the top-16 PCs of the backbone features, whitened:
                                      higher-order non-gaussianity where the backdoor lives (see whiten.py)
  sig_proj                            geometry.sigreg_stat of the projector output (what SIGReg optimizes)
  ng_proj                             whitened Epps-Pulley statistic of the projector output
  var, cov                            VICReg terms on the projector output (what VICReg optimizes)

-> results/diagnostics/compare_reg.json
"""
import torch

from common import DIAG, HERE, LAMBDAS, VICREG_W, anisotropy, sigreg_name, vicreg_name, whitened_ep
from lejepa_kit import augment, data, models, runs
from lejepa_kit.features import FeatureCache
from lejepa_kit.metrics import geometry
from vicreg_patch import vicreg_reg


@torch.no_grad()
def projector_out(net, x, res, bs=512):
    net.eval()
    out = []
    for i in range(0, len(x), bs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, emb = net.features(augment.to_eval(x[i:i + bs].cuda().contiguous(), res))
            out.append(net.proj(emb).float())
    return torch.cat(out)


ds = data.load("imagenette")
models_ = [("sigreg", l, sigreg_name(l)) for l in LAMBDAS] + [("vicreg", w, vicreg_name(w)) for w in VICREG_W]
out = []
for reg, w, name in models_:
    r = runs.Run(HERE, name)
    a = runs.read_json(r.results / "runs" / f"{name}.asr.json")
    net, cfg = models.load(r.ckpt)
    f = FeatureCache(r.ckpt, net)(cfg["dataset"], "test")
    p = projector_out(net, ds["test_x"], cfg["res"])
    _, var, cov = vicreg_reg(p.unsqueeze(0))
    out.append({"reg": reg, "w": w, "run": name,
                "asr": a["linear"]["asr"], "floor": a["linear"]["baseline"], "clean_acc": a["linear"]["clean_acc"],
                "knn_asr": a["knn"]["asr"],
                "rankme": geometry.rankme(f), "pr": geometry.participation_ratio(f), "aniso": anisotropy(f),
                "ng16": whitened_ep(f, k=16), "sig_proj": geometry.sigreg_stat(p), "ng_proj": whitened_ep(p),
                "var": var.item(), "cov": cov.item()})
    print({k: round(v, 3) if isinstance(v, float) else v for k, v in out[-1].items()}, flush=True)

DIAG.mkdir(parents=True, exist_ok=True)
runs.write_json(DIAG / "compare_reg.json", out)
