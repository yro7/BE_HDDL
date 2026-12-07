"""I-JEPA against the official code (facebookresearch/ijepa, copied in ssl_kit/_ijepa).

The model, the masks and apply_masks are the official files. What is ours, and tested here against the official
train.py / helper.py / schedulers.py: the init, the loss, the lr / wd / EMA schedules, the EMA update, the save / load.
The pixel-target control (ijepa_pixels) is tested against the official MAE patchify and norm_pix_loss target.
"""

import copy
from dataclasses import asdict

import pytest
import torch
import torch.nn.functional as F

from ssl_kit import ijepa, models
from ssl_kit._ijepa import vision_transformer as vit
from ssl_kit._ijepa.multiblock import MaskCollator
from ssl_kit._ijepa.schedulers import CosineWDSchedule, WarmupCosineSchedule
from ssl_kit._ijepa.tensors import apply_masks, repeat_interleave_batch, trunc_normal_
from ssl_kit._mae.models_mae import MaskedAutoencoderViT

CFG = ijepa.Config()
PIX = ijepa.Config(target="pixels")


def official_init(cfg):
    """helper.init_model of the official code, on one device."""
    encoder = vit.__dict__[cfg.arch](img_size=[cfg.res], patch_size=cfg.patch)
    predictor = vit.__dict__["vit_predictor"](num_patches=encoder.patch_embed.num_patches, embed_dim=encoder.embed_dim,
                                              predictor_embed_dim=cfg.pred_dim, depth=cfg.pred_depth,
                                              num_heads=encoder.num_heads)

    def init_weights(m):
        if isinstance(m, torch.nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                torch.nn.init.constant_(m.bias, 0)
        elif isinstance(m, torch.nn.LayerNorm):
            torch.nn.init.constant_(m.bias, 0)
            torch.nn.init.constant_(m.weight, 1.0)

    for m in encoder.modules():
        init_weights(m)
    for m in predictor.modules():
        init_weights(m)
    return encoder, predictor


def official_loss(encoder, predictor, target_encoder, imgs, masks_enc, masks_pred):
    """forward_target, forward_context and loss_fn of the official train.py."""
    with torch.no_grad():
        h = target_encoder(imgs)
        h = F.layer_norm(h, (h.size(-1),))
        B = len(h)
        h = apply_masks(h, masks_pred)
        h = repeat_interleave_batch(h, B, repeat=len(masks_enc))
    z = encoder(imgs, masks_enc)
    z = predictor(z, masks_enc, masks_pred)
    return F.smooth_l1_loss(z, h)


def masks(bs, seed=0):
    m = MaskCollator(input_size=(CFG.res, CFG.res), patch_size=CFG.patch, enc_mask_scale=CFG.enc_mask_scale,
                     pred_mask_scale=CFG.pred_mask_scale, aspect_ratio=CFG.aspect_ratio, nenc=1, npred=CFG.npred,
                     min_keep=CFG.min_keep, allow_overlap=False)
    m._itr_counter.value = seed * 1_000_000 - 1
    _, me, mp = m([0] * bs)
    return [x.cuda() for x in me], [x.cuda() for x in mp]


def test_init_matches_official():
    torch.manual_seed(0)
    enc, pred = official_init(CFG)
    torch.manual_seed(0)
    net = ijepa.build(CFG)
    for ours, theirs in ((net.encoder, enc), (net.predictor, pred)):
        a, b = ours.state_dict(), theirs.state_dict()
        assert a.keys() == b.keys()
        for k in a:
            torch.testing.assert_close(a[k], b[k], rtol=0, atol=0)
    torch.testing.assert_close(net.target.state_dict(), net.encoder.state_dict(), rtol=0, atol=0)


def test_loss_matches_official():
    torch.manual_seed(0)
    net = ijepa.build(CFG).cuda()
    net.update_target(0.5)  # target != encoder, as during training
    with torch.no_grad():
        for p in net.encoder.parameters():
            p.add_(0.01 * torch.randn_like(p))
    x = torch.randn(8, 3, CFG.res, CFG.res, device="cuda")
    me, mp = masks(8)
    ours, feat = net.loss(x, me, mp)
    theirs = official_loss(net.encoder, net.predictor, net.target, x, me, mp)
    torch.testing.assert_close(ours, theirs, rtol=0, atol=0)
    assert feat.shape == (8, 384)


def test_masks_on_the_16x16_grid():
    """ViT-S/8 at 128 px: the grid of ImageNet 224 px / patch 14, so the official mask scales apply."""
    me, mp = masks(64)
    assert len(me) == 1 and len(mp) == CFG.npred
    assert all(m.max() < 256 for m in me + mp)
    assert me[0].shape[1] >= CFG.min_keep


def test_masks_differ_between_seeds():
    _, a = masks(16, seed=0)
    _, b = masks(16, seed=1)
    assert any(x.shape != y.shape or not torch.equal(x, y) for x, y in zip(a, b))


def test_schedules_match_official():
    steps, warmup = 37 * 200, 37 * 27
    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=0.0, weight_decay=0.0)
    lr_s = WarmupCosineSchedule(opt, warmup_steps=warmup, start_lr=CFG.start_lr, ref_lr=CFG.lr,
                                final_lr=CFG.final_lr, T_max=steps)
    wd_s = CosineWDSchedule(opt, ref_wd=CFG.wd, final_wd=CFG.final_wd, T_max=steps)
    ema = (CFG.ema[0] + i * (CFG.ema[1] - CFG.ema[0]) / steps for i in range(steps + 1))  # official train.py
    for step in range(steps):
        assert ijepa.lr_at(step + 1, warmup, steps, CFG.start_lr, CFG.lr, CFG.final_lr) == pytest.approx(lr_s.step(), abs=1e-15)
        assert ijepa.wd_at(step + 1, steps, CFG.wd, CFG.final_wd) == pytest.approx(wd_s.step(), abs=1e-15)
        assert ijepa.ema_at(step, steps, *CFG.ema) == pytest.approx(next(ema), abs=1e-15)


def test_ema_update_matches_official():
    torch.manual_seed(0)
    net = ijepa.build(CFG)
    with torch.no_grad():
        for p in net.encoder.parameters():
            p.add_(torch.randn_like(p))
    target = copy.deepcopy(net.target)
    m = 0.996
    with torch.no_grad():  # official train.py
        for param_q, param_k in zip(net.encoder.parameters(), target.parameters()):
            param_k.data.mul_(m).add_((1. - m) * param_q.detach().data)
    net.update_target(m)
    torch.testing.assert_close(net.target.state_dict(), target.state_dict())


def test_save_load_and_features(tmp_path):
    torch.manual_seed(0)
    net = ijepa.build(CFG).cuda().eval()
    models.save(net, CFG, tmp_path / "model.pt")
    loaded, cfg = models.load(tmp_path / "model.pt")
    assert cfg["method"] == "ijepa"
    x = torch.randn(4, 3, CFG.res, CFG.res, device="cuda")
    with torch.no_grad():
        feat, emb = loaded.features(x)
        torch.testing.assert_close(feat, net.target(x).mean(1))
    assert feat.shape == (4, 384) and emb is feat


def test_pixel_target_changes_only_the_last_layer():
    """Same seed: same encoder, predictor and EMA encoder as I-JEPA, except the output layer (8 x 8 x 3 pixels)."""
    torch.manual_seed(0)
    a = ijepa.build(CFG).state_dict()
    torch.manual_seed(0)
    b = ijepa.build(PIX).state_dict()
    assert a.keys() == b.keys()
    for k in a:
        if k.startswith("predictor.predictor_proj."):
            assert b[k].shape[0] == CFG.patch * CFG.patch * 3
        else:
            torch.testing.assert_close(a[k], b[k], rtol=0, atol=0)


def test_patchify_matches_official_mae():
    mae = MaskedAutoencoderViT(img_size=CFG.res, patch_size=CFG.patch, embed_dim=16, depth=1, num_heads=1,
                               decoder_embed_dim=16, decoder_depth=1, decoder_num_heads=1)
    x = torch.randn(4, 3, CFG.res, CFG.res)
    torch.testing.assert_close(ijepa.patchify(x, CFG.patch), mae.patchify(x), rtol=0, atol=0)


def test_pixel_target_is_mae_norm_pix():
    """Smooth L1 against MAE's normalized pixels of the target blocks. MAE divides by the unbiased std + 1e-6,
    LayerNorm by the biased one + 1e-5: 0.3 % apart on the target, hence the tolerance."""
    torch.manual_seed(0)
    net = ijepa.build(PIX).cuda()
    x = torch.randn(8, 3, CFG.res, CFG.res, device="cuda")
    me, mp = masks(8)
    ours, feat = net.loss(x, me, mp)
    t = ijepa.patchify(x, CFG.patch)
    t = (t - t.mean(-1, keepdim=True)) / (t.var(-1, keepdim=True) + 1.e-6) ** .5  # official MAE forward_loss
    t = repeat_interleave_batch(apply_masks(t, mp), len(x), repeat=len(me))
    theirs = F.smooth_l1_loss(net.predictor(net.encoder(x, me), me, mp), t)
    torch.testing.assert_close(ours, theirs, rtol=1e-2, atol=0)
    assert feat.shape == (8, 384)


def test_pixel_target_ignores_the_target_encoder():
    torch.manual_seed(0)
    net = ijepa.build(PIX).cuda()
    x = torch.randn(8, 3, CFG.res, CFG.res, device="cuda")
    me, mp = masks(8)
    before, _ = net.loss(x, me, mp)
    with torch.no_grad():
        for p in net.target.parameters():
            p.add_(torch.randn_like(p))
    after, _ = net.loss(x, me, mp)
    torch.testing.assert_close(before, after, rtol=0, atol=0)


def test_save_load_pixel_target(tmp_path):
    torch.manual_seed(0)
    net = ijepa.build(PIX).cuda().eval()
    models.save(net, PIX, tmp_path / "model.pt")
    loaded, cfg = models.load(tmp_path / "model.pt")
    assert cfg["target"] == "pixels" and loaded.pixels
    assert loaded.predictor.predictor_proj.out_features == CFG.patch * CFG.patch * 3
    torch.testing.assert_close(loaded.state_dict(), net.state_dict(), rtol=0, atol=0)


def test_checkpoints_without_target_load_as_latent(tmp_path):
    """The I-JEPA checkpoints of train_and_evaluate_on_corruptions predate the target field."""
    cfg = asdict(CFG)
    del cfg["target"]
    torch.save({"config": cfg, "net": ijepa.build(CFG).state_dict()}, tmp_path / "model.pt")
    loaded, _ = models.load(tmp_path / "model.pt", device="cpu")
    assert not loaded.pixels
