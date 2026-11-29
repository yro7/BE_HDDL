"""Compare nos corruptions (src/ijepa_kit/corrupt.py) aux fichiers officiels CIFAR-10-C, sur les 1000 premières images du test.
Déterministes : l'écart doit être nul ou minuscule. Aléatoires : on compare l'écart moyen à l'image propre et la std du résidu.
Usage : bash scripts/py.sh scripts/check_corruptions.py [--severity 5]
"""
import argparse
import os
from pathlib import Path

import numpy as np

from ijepa_kit import data as D
from ijepa_kit.corrupt import CORRUPTIONS, corrupt_images

DETERMINISTIC = {"defocus_blur", "zoom_blur", "contrast", "brightness", "pixelate", "jpeg_compression"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--severity", type=int, default=5)
    ap.add_argument("--n", type=int, default=1000)
    a = ap.parse_args()
    cdir = Path(os.environ["HDDL_SCRATCH"]) / "data" / "cifar10c"
    x = D.load_cifar10()["x_test"][:a.n]
    lo = (a.severity - 1) * 10000
    print(f"{'corruption':18s} {'type':6s} {'|nous-off|':>10s} {'max':>5s} {'|nous-clean|':>12s} {'|off-clean|':>11s} {'std res nous':>12s} {'std res off':>11s}")
    for c in sorted(CORRUPTIONS):
        off = np.load(cdir / f"{c}.npy", mmap_mode="r")[lo:lo + a.n].astype(np.float32)
        ours = corrupt_images(x, c, a.severity, seed=0)[0].astype(np.float32)
        cl = x.astype(np.float32)
        print(f"{c:18s} {'det' if c in DETERMINISTIC else 'alea':6s} {np.abs(ours - off).mean():10.3f} {np.abs(ours - off).max():5.0f} "
              f"{np.abs(ours - cl).mean():12.3f} {np.abs(off - cl).mean():11.3f} {(ours - cl).std():12.3f} {(off - cl).std():11.3f}")


if __name__ == "__main__":
    main()
