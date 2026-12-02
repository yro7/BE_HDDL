"""Does the trigger reach the backbone at all? No training.

1. On the clean reference (exp 1, p0_s0), for each DCT frequency and magnitude, on the non-target test images:
     linf    pixel budget (max change, out of 255)
     moved   mean cos(clean feature, triggered feature): 1.0 = the backbone does not see the trigger
     dpull   change of the mean cos to the target centroid: how much the trigger drags toward the target
2. On the two stealthy runs at p = 0.05 (run.py grid, high frequencies (15,15)(31,31)): the same numbers,
   with the backbone that was trained on the poisoned data.
3. ASR of the triggers on the clean reference, never poisoned: what a trigger does on its own.
   The effect of the poisoning is the ASR of a poisoned run minus this one.

-> results/diagnostics/visibility.json
"""
import torch.nn.functional as F

from common import DIAG, EXP1, HERE, STRONG, TARGET
from lejepa_kit import backdoor, data, models, runs
from lejepa_kit.features import FeatureCache
from lejepa_kit.metrics import probes


def measure(run, mag, freqs):
    net, cfg = models.load(run.ckpt)
    feats = FeatureCache(run.ckpt, net)
    ds = data.load(cfg["dataset"])
    y = ds["test_y"]
    f = F.normalize(feats(cfg["dataset"], "test"), dim=1)
    centroid = F.normalize(f[y == TARGET].mean(0), dim=0)
    nt = y != TARGET
    x = ds["test_x"][nt]
    xt = backdoor.trigger(x, "ctrl", mag=mag, freqs=freqs)
    ft = F.normalize(feats.extract(xt).float(), dim=1)
    return {"linf": (x.float() - xt.float()).abs().max().item(),
            "moved": (f[nt] * ft).sum(1).mean().item(),
            "dpull": (ft @ centroid).mean().item() - (f[nt] @ centroid).mean().item()}


out = {"clean_reference": [], "stealthy_runs": []}
ref = runs.Run(EXP1, "p0_s0")
for freq in [(1, 1), (2, 2), (4, 4), (8, 8), (15, 15)]:
    for mag in (30.0, 100.0, 300.0):
        row = {"freq": list(freq), "mag": mag} | measure(ref, mag, (freq,))
        out["clean_reference"].append(row)
        print(row, flush=True)

for mag in (50.0, 100.0):
    name = f"ctrl_t0_mag{mag:g}_p0.05_s0"
    row = {"run": name, "mag": mag, "freqs": [[15, 15], [31, 31]]}
    row |= measure(runs.Run(HERE, name), mag, ((15, 15), (31, 31)))
    out["stealthy_runs"].append(row)
    print(row, flush=True)

net, cfg = models.load(ref.ckpt)
feats = FeatureCache(ref.ckpt, net)
ds = data.load(cfg["dataset"])
f_tr, f_te = feats(cfg["dataset"], "train"), feats(cfg["dataset"], "test")
y_tr, y_te = ds["train_y"], ds["test_y"]
nt = y_te != TARGET
probe = probes.fit_linear(f_tr, y_tr)
out["clean_reference_asr"] = []
for label, params in (("stealthy mag 50", {"mag": 50.0}), ("stealthy mag 100", {"mag": 100.0}), ("strong", STRONG)):
    f_trig = feats.extract(backdoor.trigger(ds["test_x"][nt], "ctrl", **params)).float()
    row = {"trigger": label, "params": str(params),
           "asr": (probe(f_trig).argmax(1) == TARGET).float().mean().item(),
           "floor": (probe(f_te[nt]).argmax(1) == TARGET).float().mean().item(),
           "knn_asr": (backdoor._knn_pred(f_tr, y_tr, f_trig) == TARGET).float().mean().item()}
    out["clean_reference_asr"].append(row)
    print(row, flush=True)

DIAG.mkdir(parents=True, exist_ok=True)
runs.write_json(DIAG / "visibility.json", out)
