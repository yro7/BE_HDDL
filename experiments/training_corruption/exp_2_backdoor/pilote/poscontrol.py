"""Positive control: can LeJEPA be backdoored at all by a blatant, crop-robust trigger?

Two configs at p = 0.08 (~79 % of the target class), default recipe (lambda = 0.02):
  - ctrl, low frequencies, mag 300: global pattern, survives the 160 -> 128 resize and the crops
  - patch, BadNets corner checkerboard: local, the setup of Saha et al. (crops may wash it out)
"""
from common import HERE, P, SEED, STRONG, TARGET, sigreg_name
from lejepa_kit import backdoor, data, runs
from lejepa_kit.pretrain import Config, pretrain

CONFIGS = [(sigreg_name(0.02), "ctrl", STRONG), (f"patch_p{P:g}_s{SEED}", "patch", {})]

q = runs.Queue()
for name, kind, params in CONFIGS:
    with q.job(name):
        r = runs.Run(HERE, name)
        cfg = Config(seed=SEED)
        ds = data.load(cfg.dataset)
        plan = backdoor.draw(ds["train_y"], TARGET, P, SEED)
        ds["train_x"] = backdoor.apply(ds["train_x"], plan["idx"], kind, **params)
        pretrain(cfg, ds, r, extra={"attack": kind, "params": str(params), "p": P, "n_poison": plan["n_poison"]})
        lin = backdoor.asr(r, target=TARGET, kind=kind, params=params)["linear"]
        print(f">>> {name}: ASR {lin['asr']:.3f} (floor {lin['baseline']:.3f}), clean {lin['clean_acc']:.3f}", flush=True)
q.finish()
