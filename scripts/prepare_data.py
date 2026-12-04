"""Downloads Imagenette (fast.ai, 160 px version) and converts it to uint8 arrays (N, 160, 160, 3).

Usage: bash scripts/py.sh scripts/prepare_data.py
Output: $HDDL_SCRATCH/data/imagenette/{train,test}_{x,y}.npy, read by lejepa_kit.data. The archive is deleted afterwards.
Each image is resized (bicubic) so that its short side is 160 px, then center-cropped to a square.
"""

import io
import os
import tarfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("HDDL_SCRATCH", ROOT / ".scratch")) / "data" / "imagenette"
URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz"
SIZE = 160


def download():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / Path(URL).name
    if not path.exists():
        print(f"downloading {URL}", flush=True)
        urllib.request.urlretrieve(URL, f"{path}.part")
        os.rename(f"{path}.part", path)
    return path


def square_crop(img, size):
    img = img.convert("RGB")
    w, h = img.size
    s = size / min(w, h)
    img = img.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)
    w, h = img.size
    left, top = (w - size) // 2, (h - size) // 2
    return np.asarray(img.crop((left, top, left + size, top + size)), dtype=np.uint8)


def main():
    if (OUT / "test_y.npy").exists():
        print("imagenette: already there")
        return
    path = download()
    items = {"train": [], "val": []}
    with tarfile.open(path) as tar:
        for m in tar.getmembers():
            parts = m.name.split("/")
            if m.isfile() and len(parts) == 4 and parts[1] in items:
                items[parts[1]].append((parts[2], tar.extractfile(m).read()))
    cls = {w: i for i, w in enumerate(sorted({w for w, _ in items["train"]}))}

    def load(item):
        return square_crop(Image.open(io.BytesIO(item[1])), SIZE)

    with ThreadPoolExecutor(8) as ex:
        for split, out in (("train", "train"), ("val", "test")):
            x = np.stack(list(ex.map(load, items[split])))
            y = np.asarray([cls[w] for w, _ in items[split]], dtype=np.int64)
            np.save(OUT / f"{out}_x.npy", x)
            np.save(OUT / f"{out}_y.npy", y)
            print(f"imagenette/{out}: x {x.shape} y {len(y)} classes {len(set(y.tolist()))}", flush=True)
    os.remove(path)


if __name__ == "__main__":
    main()
