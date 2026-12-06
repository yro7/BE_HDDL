"""SIGReg dose-response: the positive-control attack, retrained for each SIGReg weight lambda.

lambda = 0 removes SIGReg (the anti-collapse term): the representation collapses, kept as a reference only.
"""
from common import HERE, LAMBDAS, P, SEED, STRONG, TARGET, sigreg_name
from lejepa_kit import backdoor, data, runs
from lejepa_kit.pretrain import Config, pretrain

q = runs.Queue()
for lamb in LAMBDAS:
    with q.job(f"lamb{lamb:g}"):
        r = runs.Run(HERE, sigreg_name(lamb))
        cfg = Config(seed=SEED, lamb=lamb)
        ds = data.load(cfg.dataset)
        plan = backdoor.draw(ds["train_y"], TARGET, P, SEED)
        ds["train_x"] = backdoor.apply(ds["train_x"], plan["idx"], "ctrl", **STRONG)
        pretrain(cfg, ds, r, extra={"attack": "ctrl", "params": str(STRONG), "p": P, "lamb": lamb,
                                    "n_poison": plan["n_poison"]})
        lin = backdoor.asr(r, target=TARGET, kind="ctrl", params=STRONG)["linear"]
        print(f">>> lambda={lamb}: ASR {lin['asr']:.3f} (floor {lin['baseline']:.3f}), "
              f"clean {lin['clean_acc']:.3f}", flush=True)
q.finish()
