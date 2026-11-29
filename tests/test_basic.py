"""Vérifications de base d'ijepa_kit. Usage : bash scripts/py.sh tests/test_basic.py (sur gpu2, un GPU visible)."""
import torch

from ijepa_kit.loss import ijepa_loss
from ijepa_kit.metrics.probes import knn_accuracy
from ijepa_kit.models import build_encoder_predictor
from ijepa_kit.schedules import ema_at, lr_at, wd_at
from ijepa_kit.vendor.multiblock import MaskCollator
from ijepa_kit.vendor.schedulers import CosineWDSchedule, WarmupCosineSchedule


def test_schedules_match_official():
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([{"params": [p]}])
    total, warm = 1000, 100
    lr_s = WarmupCosineSchedule(opt, warmup_steps=warm, start_lr=2e-4, ref_lr=1e-3, T_max=total, final_lr=1e-6)
    wd_s = CosineWDSchedule(opt, ref_wd=0.04, final_wd=0.4, T_max=total)
    for step in range(1, total + 1):
        assert abs(lr_s.step() - lr_at(step, warm, total, 2e-4, 1e-3, 1e-6)) < 1e-12
        assert abs(wd_s.step() - wd_at(step, total, 0.04, 0.4)) < 1e-12
    assert ema_at(0, total, 0.996, 1.0) == 0.996 and abs(ema_at(total, total, 0.996, 1.0) - 1.0) < 1e-12


def test_masks_16x16():
    c = MaskCollator(input_size=32, patch_size=2, pred_mask_scale=(0.15, 0.2), enc_mask_scale=(0.85, 1.0),
                     aspect_ratio=(0.75, 1.5), nenc=1, npred=4, allow_overlap=False, min_keep=10)
    batch = [(torch.zeros(3, 32, 32), 0)] * 8
    _, me, mp = c(batch)
    assert len(me) == 1 and len(mp) == 4
    print("tokens contexte", me[0].shape, "tokens cibles par bloc", mp[0].shape)
    assert me[0].shape[1] >= 10 and mp[0].shape[1] >= 10


def test_forward_backward():
    enc, pred = build_encoder_predictor("vit_small", 2, 32, 6, 384)
    tgt = build_encoder_predictor("vit_small", 2, 32, 6, 384)[0]
    c = MaskCollator(input_size=32, patch_size=2, pred_mask_scale=(0.15, 0.2), enc_mask_scale=(0.85, 1.0),
                     aspect_ratio=(0.75, 1.5), nenc=1, npred=4, allow_overlap=False, min_keep=10)
    (imgs, _), me, mp = c([(torch.randn(3, 32, 32), 0)] * 16)
    enc, pred, tgt, imgs = enc.cuda(), pred.cuda(), tgt.cuda(), imgs.cuda()
    me, mp = [m.cuda() for m in me], [m.cuda() for m in mp]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = ijepa_loss(enc, pred, tgt, imgs, me, mp)
    loss.backward()
    assert torch.isfinite(loss) and all(p.grad is not None for p in enc.parameters() if p.requires_grad)


def test_knn_separable():
    torch.manual_seed(0)
    y = torch.arange(10).repeat(50)
    feat = torch.nn.functional.one_hot(y, 10).float() + 0.05 * torch.randn(500, 10)
    assert knn_accuracy(feat[:400], y[:400], feat[400:], y[400:]) == 1.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK", name)
