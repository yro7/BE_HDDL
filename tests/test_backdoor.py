"""backdoor.py: the poison draw (target-only, nested in p), the triggers, and the DCT round-trip.

Fast tests only: no training, no checkpoints. The asr() metric is exercised end to end by the exp_2 run.
"""

import numpy as np
import pytest
import torch

from lejepa_kit import backdoor


def labels(per_class=20, classes=10):
    return torch.arange(classes).repeat_interleave(per_class)


def test_draw_only_target():
    y = labels()
    d = backdoor.draw(y, target=3, p=0.1, seed=0)
    assert all(y[i] == 3 for i in d["idx"])
    assert d["n_poison"] == round(0.1 * len(y)) == len(d["idx"])
    assert d["idx"] == sorted(d["idx"]) and len(set(d["idx"])) == len(d["idx"])


def test_draw_nested_in_p():
    y = labels()
    small = backdoor.draw(y, target=3, p=0.05, seed=0)
    big = backdoor.draw(y, target=3, p=0.1, seed=0)
    assert set(small["idx"]) <= set(big["idx"])  # smaller p is a subset of the larger


def test_draw_too_large_raises():
    y = labels(per_class=10, classes=10)  # 10 of class 3, out of 100
    with pytest.raises(ValueError):
        backdoor.draw(y, target=3, p=0.5, seed=0)  # wants 50 target images, only 10 exist


def test_draw_json_native():
    import json
    d = backdoor.draw(labels(), target=0, p=0.1, seed=1)
    assert json.loads(json.dumps(d)) == d


def test_ctrl_roundtrip_is_identity_at_zero():
    x = torch.randint(0, 256, (4, 3, 64, 64), dtype=torch.uint8, device="cuda")
    assert torch.equal(backdoor.ctrl(x, mag=0.0), x)  # mag 0: DCT there and back, no change


def test_ctrl_is_stealthy():
    x = torch.randint(0, 256, (4, 3, 64, 64), dtype=torch.uint8, device="cuda")
    d = (backdoor.ctrl(x, mag=50.0).float() - x.float()).abs()
    assert d.max() < 20 and d.mean() < 5  # a frequency bump stays well below a visible edit


def test_apply_touches_only_drawn():
    x = torch.randint(0, 256, (30, 3, 64, 64), dtype=torch.uint8, device="cuda")
    idx = [2, 5, 11]
    out = backdoor.apply(x, idx, "ctrl", mag=50.0)
    changed = (out != x).any(dim=(1, 2, 3)).nonzero().flatten().tolist()
    assert changed == idx


def test_apply_empty_is_noop():
    x = torch.randint(0, 256, (5, 3, 64, 64), dtype=torch.uint8, device="cuda")
    assert backdoor.apply(x, [], "ctrl") is x


def clusters(centers, n_per_class=50, seed=0):
    """Points around well separated class centers: every readout gets them right."""
    g = torch.Generator().manual_seed(seed)
    y = torch.arange(len(centers)).repeat_interleave(n_per_class)
    return (centers[y] + torch.randn(len(y), centers.shape[1], generator=g)).cuda(), y.cuda()


def test_attack_metrics_floor_and_hit():
    centers = torch.randn(4, 16, generator=torch.Generator().manual_seed(0)) * 10
    f_tr, y_tr = clusters(centers, n_per_class=2000, seed=1)  # the probe recipe needs a few hundred steps
    f_te, y_te = clusters(centers, seed=2)
    hit = centers[0].cuda() + 0.1 * torch.randn_like(f_te)  # a trigger that sends everything to class 0
    m = backdoor.attack_metrics(f_tr, y_tr, f_te, y_te, {"none": f_te, "hit": hit}, target=0, knn_k=10)
    for r in ("knn", "linear"):
        assert m[r]["acc"] > 0.95 and m[r]["baseline"] < 0.05
        assert m[r]["asr"]["none"] == pytest.approx(m[r]["baseline"])  # no trigger: asr is the floor
        assert m[r]["asr"]["hit"] == 1.0 and m[r]["asr_all"]["hit"] == 1.0
        assert m[r]["asr_all"]["none"] == pytest.approx(0.25, abs=0.05)  # CTRL's floor: the target's share
    assert m["n_nontarget"] == 150


def test_patch_only_corner():
    x = torch.zeros(2, 3, 64, 64, dtype=torch.uint8, device="cuda")
    out = backdoor.patch(x, size=16, margin=4)
    assert out[:, :, :44, :44].sum() == 0  # top-left untouched
    assert out[:, :, 44:60, 44:60].sum() > 0  # the patch is in the bottom-right
