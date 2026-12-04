"""Evaluates a local I-JEPA run (trained with Mehdi's code) like the LeJEPA runs: same probes, kNN, invariance, CIFAR-10-C.

  bash scripts/py.sh experiments/pilote_ijepa_vs_lejepa/eval_ijepa.py ijepa_e100_p0_s0
"""

import sys

from common import IJEPA_SCRATCH, evaluate_ijepa

if __name__ == "__main__":
    for name in sys.argv[1:]:
        evaluate_ijepa(name, IJEPA_SCRATCH / "runs" / name / "encoder_final.pt")
