"""Runs Mehdi's scripts/train.py as is, with activation checkpointing on the ViT blocks.

His batch of 512 (ViT-S/2, 256 tokens) needs more than the ~37 GB left on the L40S (other services hold 7 GB).
Checkpointing recomputes each block's forward in the backward: same math, less memory, slower.
Run with his venv, from his tree:

  bash /scratch/hddl/ijepa_mehdi/scripts/py.sh /root/hddl/experiments/pilote_ijepa_vs_lejepa/ijepa_train.py --config ...
"""

import runpy
import sys
from pathlib import Path

import torch
from ijepa_kit.vendor import vision_transformer as vit
from torch.utils.checkpoint import checkpoint

forward = vit.Block.forward


def ckpt_forward(self, x, return_attention=False):
    if return_attention or not torch.is_grad_enabled():  # the EMA target encoder runs under no_grad
        return forward(self, x, return_attention)
    return checkpoint(forward, self, x, use_reentrant=False)


vit.Block.forward = ckpt_forward
script = Path.cwd() / "scripts" / "train.py"
sys.argv = [str(script)] + sys.argv[1:]
runpy.run_path(str(script), run_name="__main__")
