"""Trace les courbes de runs : bash scripts/py.sh scripts/plot_runs.py out.png nom1 nom2 ..."""
import os
import sys
from pathlib import Path

from ijepa_kit.viz import plot_training

out, names = sys.argv[1], sys.argv[2:]
runs = {n: str(Path(os.environ["HDDL_RESULTS"]) / n / "metrics.jsonl") for n in names}
plot_training(runs, out)
