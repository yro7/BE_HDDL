"""Control for the epochs: the exp_0 pilot's LeJEPA ViT-S/4 on CIFAR-10, 200 epochs, same recipe as run.py.

Linked (not copied) into this pilot's run folder, so the feature cache stays here and exp_0 is left untouched.
"""

from common import RUNS, HERE, evaluate_c10c
from lejepa_kit import runs

SRC = RUNS.parent / "exp_0_pilote" / "cifar10_vit_small4_r32_e200_s0" / "model.pt"

if __name__ == "__main__":
    r = runs.Run(HERE, "exp0_vits4_e200_p0_s0")
    if not r.ckpt.exists():
        r.ckpt.parent.mkdir(parents=True, exist_ok=True)
        r.ckpt.symlink_to(SRC)
    evaluate_c10c(r)
