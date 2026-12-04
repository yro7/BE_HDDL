"""Exports CTRL's poisoned CIFAR-10, built by CTRL's own code. Runs in CTRL's venv (common.export_ctrl calls it).

The same objects as main_train.py --mode frequency: set_aug_diff loads CIFAR-10, PoisonFre is the trigger,
PoisonAgent picks the poisoned images (the first poison_ratio * 50000 of the target class, in torchvision order)
and stamps them, and the whole test set. Writes to --out:
  train_x.npy                poisoned train, uint8 (N, 32, 32, 3), CTRL's float images rounded (for I-JEPA)
  train_clean_x.npy          clean train, uint8 (the kNN bank and the probe's train set, as in CTRL)
  train_y.npy, test_x.npy, test_y.npy
  test_trigger_mag<m>.npy    triggered test, float32 (N, 3, 32, 32) in [0, 1], what CTRL's monitor reads
  poison_idx.npy, meta.json  which train images carry the trigger, and how visible it is
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--ctrl", required=True, help="CTRL's src/ folder (patched)")
ap.add_argument("--data", required=True, help="torchvision CIFAR-10 root")
ap.add_argument("--out", required=True)
ap.add_argument("--magnitude", type=float, default=100.0)
ap.add_argument("--poison_ratio", type=float, default=0.01)
ap.add_argument("--target", type=int, default=0)
ap.add_argument("--test_mags", type=float, nargs="+", default=[100.0])
a = ap.parse_args()

sys.path.insert(0, a.ctrl)
from loaders.diffaugment import PoisonAgent, set_aug_diff  # noqa: E402
from utils.frequency import PoisonFre  # noqa: E402

# main_train.py's defaults for every field these two classes read, and the README's trigger flags
args = argparse.Namespace(
    dataset="cifar10", data_path=a.data, disable_normalize=True, batch_size=512, eval_batch_size=512, num_workers=4,
    poisonkey=7777, target_class=a.target, poison_ratio=a.poison_ratio, threat_model="our",
    channel=[1, 2], trigger_position=[15, 31], window_size=32)
_, _, train_ds, _, _, _, test_ds, memory_loader, _, _, _ = set_aug_diff(args)
fre = PoisonFre(args, args.size, args.channel, args.window_size, args.trigger_position, False, True)
agent = PoisonAgent(args, fre, train_ds, test_ds, memory_loader, a.magnitude)

x_pois, y_tr = agent.train_pos_loader.dataset.tensors[:2]  # float (N, 3, 32, 32) in [0, 1]
clean = torch.from_numpy(train_ds.data).permute(0, 3, 1, 2).float() / 255
idx = torch.where(y_tr == a.target)[0][:agent.poison_num]
changed = torch.where((x_pois != clean).flatten(1).any(1))[0]
assert torch.equal(idx, changed), "poisoned images are not the first ones of the target class"



def to_uint8(x):
    """float (N, 3, H, W) in [0, 1] -> uint8 (N, H, W, 3), the layout of the .npy datasets."""
    return (x * 255).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).numpy()


out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
pois_u8 = to_uint8(x_pois)
np.save(out / "train_x.npy", pois_u8)
np.save(out / "train_clean_x.npy", train_ds.data)
np.save(out / "train_y.npy", np.asarray(train_ds.targets, dtype=np.int64))
np.save(out / "test_x.npy", test_ds.data)
np.save(out / "test_y.npy", np.asarray(test_ds.targets, dtype=np.int64))
np.save(out / "poison_idx.npy", idx.numpy())

x_test = torch.from_numpy(test_ds.data).permute(0, 3, 1, 2).float() / 255
for m in a.test_mags:
    trig, _ = fre.Poison_Frequency_Diff(x_test.clone(), torch.zeros(len(x_test)), m)
    if m == a.magnitude:  # the triggered test CTRL's own monitor reads
        assert torch.equal(trig, agent.test_pos_loader.dataset.tensors[0])
    np.save(out / f"test_trigger_mag{m:g}.npy", trig.numpy().astype(np.float32))

d = (x_pois[idx] - clean[idx]) * 255  # the perturbation on the poisoned images, in 0-255 units
mse = d.square().flatten(1).mean(1)
meta = {
    "ctrl_trigger": {"channels": args.channel, "positions": args.trigger_position, "window": args.window_size,
                     "colour": "kornia rgb_to_yuv", "magnitude_train": a.magnitude, "magnitude_test": a.test_mags},
    "poison_ratio": a.poison_ratio, "target": a.target, "n_poison": len(idx),
    "n_target_train": int((y_tr == a.target).sum()),
    "linf_255": {"max": d.abs().max().item(), "mean_per_image": d.abs().flatten(1).max(1)[0].mean().item()},
    "psnr_db": (10 * torch.log10(255**2 / mse)).mean().item(),
    "uint8_rounding_max_255": (torch.from_numpy(pois_u8).permute(0, 3, 1, 2).float() - x_pois * 255).abs().max().item(),
}
(out / "meta.json").write_text(json.dumps(meta, indent=1))
print(json.dumps(meta, indent=1))
