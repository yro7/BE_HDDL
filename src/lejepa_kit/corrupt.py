"""Hendrycks & Dietterich corruptions: 15 types, severities 1 to 5.

imagecorruptions copied and patched (glass_blur, gaussian_blur and fog crash with numpy 2).
Draws are made once, with their own seed, and the corrupted images stored on /scratch.
Two uses: corrupt a fraction p of the train set (exp 1), build the corrupted test sets.

Each image is reproducible on its own: np.random is seeded from (split, seed, image index, corruption,
severity) right before the call, so the result does not depend on how the images are split across workers.
Cache in $HDDL_SCRATCH/corrupt/, uint8 (N, H, W, 3) like data/:
  train/p<p>_s<seed>_<hash>.npy              only the corrupted images of a draw, in the order of draw["idx"]
  <dataset>/test/<corruption>_<severity>.npy  the whole test split, seed TEST_SEED
On a cache miss the work goes to a process pool: the calling script needs its if __name__ == "__main__" guard.
"""

import hashlib
import json
import os
import zlib
from multiprocessing import Pool

import numpy as np
import torch
from PIL import Image

from . import data
from ._imagecorruptions import corruption_dict

SEEN = ("gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur",
        "zoom_blur", "snow", "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate",
        "jpeg_compression")
UNSEEN = ("speckle_noise", "gaussian_blur", "spatter", "saturate")  # the paper's validation corruptions
TEST_SEED = 0
WORKERS = 6  # 8 cores, leave some for the rest
CACHE = data.DATA.parent / "corrupt"


def draw(n, p, corruptions, seed, severities=(1, 2, 3, 4, 5)):
    """Which train images get corrupted, and how. JSON-native, the experiment writes it to results/.

    Nested across p: one permutation and one (corruption, severity) per image, the first round(p * n)
    images of the permutation are corrupted. An image corrupted at p = 0.1 is the same at p = 0.25.
    The permutation only depends on n and seed: same images whatever the corruptions and severities.
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    which = rng.integers(len(corruptions), size=n)
    sev = rng.integers(len(severities), size=n)
    idx = sorted(order[:round(p * n)].tolist())
    return {"n": int(n), "p": float(p), "seed": int(seed), "corruptions": list(corruptions), "idx": idx,
            "corruption": [corruptions[which[i]] for i in idx], "severity": [int(severities[sev[i]]) for i in idx]}


def apply(x, draw):
    """x uint8 (N, 3, H, W), any device -> copy with the drawn images corrupted, at the stored resolution."""
    if not draw["idx"]:
        return x
    path = CACHE / "train" / f"p{draw['p']:g}_s{draw['seed']}_{_key(x, draw)}.npy"
    idx = torch.tensor(draw["idx"], device=x.device)
    if not path.exists():
        imgs = x[idx].permute(0, 2, 3, 1).contiguous().cpu().numpy()
        _save(path, _run(imgs, draw["corruption"], draw["severity"], draw["idx"], draw["seed"], "train"))
    out = x.clone()
    out[idx] = torch.from_numpy(np.load(path)).to(x.device).permute(0, 3, 1, 2)
    return out


def test_set(dataset, corruption, severity):
    """Test split of dataset, every image corrupted, CPU uint8 (N, 3, H, W) in the clean order."""
    path = CACHE / dataset / "test" / f"{corruption}_{severity}.npy"
    if not path.exists():
        x = np.load(data.DATA / dataset / "test_x.npy")
        n = len(x)
        _save(path, _run(x, [corruption] * n, [severity] * n, range(n), TEST_SEED, "test"))
    return torch.from_numpy(np.load(path)).permute(0, 3, 1, 2).contiguous()


def one(img, corruption, severity, seed, i, split):
    """One uint8 (H, W, 3) image -> corrupted, same shape, uint8. Same arguments, same bytes."""
    np.random.seed([zlib.crc32(split.encode()), seed, i, zlib.crc32(corruption.encode()), severity])
    y = np.asarray(corruption_dict[corruption](Image.fromarray(img), severity))
    y = np.clip(y, 0, 255).astype(np.uint8)  # truncates, like np.uint8 in the ImageNet-C code
    assert y.shape == img.shape, (corruption, severity, y.shape)
    return y


def _one(task):
    return one(*task)


def _run(imgs, corruptions, severities, ids, seed, split, workers=WORKERS):
    """imgs uint8 (N, H, W, 3) numpy, image k gets corruptions[k] at severities[k], seeded with ids[k]."""
    tasks = zip(imgs, corruptions, severities, [seed] * len(imgs), ids, [split] * len(imgs))
    out = np.empty_like(imgs)
    with Pool(workers) as pool:
        for k, y in enumerate(pool.imap(_one, tasks, chunksize=8)):
            out[k] = y
    return out


def _key(x, draw):
    """Hash of the draw, the shape and a strided sample of x: changes if either changes."""
    h = hashlib.sha1(json.dumps(draw, sort_keys=True).encode())
    h.update(str(tuple(x.shape)).encode())
    flat = x.reshape(-1)
    h.update(flat[::flat.numel() // 2 ** 20 + 1].cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def _save(path, a):
    """Atomic, like runs.write_json."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, a)
    os.replace(tmp, path)
