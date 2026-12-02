"""SIGReg swapped for VICReg, same poisoned data as the lambda sweep.

Does any anti-collapse regularizer protect as well as SIGReg, or is it specific to SIGReg?
w < 0.27 learns too slowly (online probe at 0.22 at epoch 10, vs 0.42-0.46 for SIGReg): w = 0.03 and 0.1
were stopped early and are not in results/.

  bash scripts/py.sh experiments/training_corruption/exp_2_backdoor/pilote/vicreg.py [w ...]   # default: VICREG_W
"""
import sys

from common import HERE, P, SEED, STRONG, TARGET, VICREG_W, vicreg_name  # first: puts src/ on the path
import vicreg_patch
from lejepa_kit import backdoor, data, runs
from lejepa_kit import pretrain as pt

vicreg_patch.install()
WS = [float(w) for w in sys.argv[1:]] or VICREG_W

q = runs.Queue()
for w in WS:
    with q.job(f"vicreg_w{w:g}"):
        r = runs.Run(HERE, vicreg_name(w))
        cfg = pt.Config(seed=SEED, lamb=w)
        ds = data.load(cfg.dataset)
        plan = backdoor.draw(ds["train_y"], TARGET, P, SEED)
        ds["train_x"] = backdoor.apply(ds["train_x"], plan["idx"], "ctrl", **STRONG)
        pt.pretrain(cfg, ds, r, extra={"reg": "vicreg", "w": w, "cov_w": vicreg_patch.COV_W, "attack": "ctrl",
                                       "params": str(STRONG), "p": P, "n_poison": plan["n_poison"]})
        lin = backdoor.asr(r, target=TARGET, kind="ctrl", params=STRONG)["linear"]
        print(f">>> vicreg w={w}: ASR {lin['asr']:.3f} (floor {lin['baseline']:.3f}), "
              f"clean {lin['clean_acc']:.3f}", flush=True)
q.finish()
