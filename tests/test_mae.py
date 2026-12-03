"""MAE against the official code (facebookresearch/mae, copied in lejepa_kit/_mae).

The model is the official file. What is ours, and tested here against the official models_mae.py / lr_sched.py /
main_pretrain.py: the build, the loss with a given mask, the lr schedule, the weight decay groups, the read-out
(mean of the encoder patch tokens), the save / load.
"""

from types import SimpleNamespace

import pytest
import torch

from lejepa_kit import mae, models
from lejepa_kit._mae import models_mae
from lejepa_kit._mae.lr_sched import adjust_learning_rate

CFG = mae.Config()


def official(cfg):
    """models_mae.mae_vit_*_patch*_dec512d8b with the sizes of our ViT-S/8 at 128 px."""
    from functools import partial

    import torch.nn as nn
    return models_mae.MaskedAutoencoderViT(
        img_size=cfg.res, patch_size=cfg.patch, embed_dim=384, depth=12, num_heads=6, decoder_embed_dim=cfg.dec_dim,
        decoder_depth=cfg.dec_depth, decoder_num_heads=cfg.dec_heads, mlp_ratio=4,
        norm_layer=partial(nn.LayerNorm, eps=1e-6), norm_pix_loss=cfg.norm_pix_loss)


def test_build_matches_official():
    torch.manual_seed(0)
    theirs = official(CFG)
    torch.manual_seed(0)
    ours = mae.build(CFG)
    a, b = ours.mae.state_dict(), theirs.state_dict()
    assert a.keys() == b.keys()
    for k in a:
        torch.testing.assert_close(a[k], b[k], rtol=0, atol=0)


def test_grid_is_16x16():
    net = mae.build(CFG)
    assert net.mae.patch_embed.num_patches == 256
    assert net.mae.pos_embed.shape == (1, 257, 384) and not net.mae.pos_embed.requires_grad


def test_loss_matches_official():
    torch.manual_seed(0)
    net = mae.build(CFG).cuda()
    x = torch.randn(8, 3, CFG.res, CFG.res, device="cuda")
    torch.manual_seed(1)  # the official random_masking draws its noise from the global RNG
    ours, feat = net.loss(x, CFG.mask_ratio)
    torch.manual_seed(1)
    theirs, _, mask = net.mae(x, CFG.mask_ratio)
    torch.testing.assert_close(ours, theirs, rtol=0, atol=0)
    assert int(mask[0].sum()) == 192  # 75 % of 256 masked
    assert feat.shape == (8, 384) and not feat.requires_grad


def test_features_match_the_unmasked_official_encoder():
    """Mean over the patch tokens does not depend on the order: the official encoder with no masking gives the same."""
    torch.manual_seed(0)
    net = mae.build(CFG).cuda().eval()
    x = torch.randn(4, 3, CFG.res, CFG.res, device="cuda")
    with torch.no_grad():
        feat, emb = net.features(x)
        tokens, _, _ = net.mae.forward_encoder(x, mask_ratio=0.0)
    torch.testing.assert_close(feat, tokens[:, 1:].mean(1), rtol=1e-4, atol=1e-4)
    assert feat.shape == (4, 384) and emb is feat


def test_lr_schedule_matches_official():
    epochs, warmup, steps = 200, 10, 37
    args = SimpleNamespace(lr=CFG.blr, min_lr=CFG.min_lr, warmup_epochs=warmup, epochs=epochs)
    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=0.0)
    for epoch in range(epochs):
        for i in range(steps):
            theirs = adjust_learning_rate(opt, i / steps + epoch, args)  # as in engine_pretrain.py
            assert mae.lr_at(epoch + i / steps, warmup, epochs, CFG.blr, CFG.min_lr) == pytest.approx(theirs, abs=1e-15)


def test_weight_decay_groups():
    """Official add_weight_decay: nothing on biases and 1-d parameters, nothing on the frozen pos_embed."""
    net = mae.build(CFG)
    groups = mae.param_groups(net, CFG.wd)
    no_decay, decay = groups
    assert no_decay["weight_decay"] == 0 and decay["weight_decay"] == CFG.wd
    assert all(p.ndim > 1 for p in decay["params"])
    assert not any(p is net.mae.pos_embed for g in groups for p in g["params"])
    n_trained = sum(1 for p in net.parameters() if p.requires_grad)
    assert len(no_decay["params"]) + len(decay["params"]) == n_trained


def test_save_load_and_features(tmp_path):
    torch.manual_seed(0)
    net = mae.build(CFG).cuda().eval()
    models.save(net, CFG, tmp_path / "model.pt")
    loaded, cfg = models.load(tmp_path / "model.pt")
    assert cfg["method"] == "mae"
    x = torch.randn(4, 3, CFG.res, CFG.res, device="cuda")
    with torch.no_grad():
        torch.testing.assert_close(loaded.features(x)[0], net.features(x)[0])


def test_encoder_is_the_size_of_ijepa_encoder():
    """Same ViT-S/8: the encoders of the two methods are the same size, only the decoder differs."""
    from lejepa_kit import ijepa
    n_mae = mae.count_encoder(mae.build(CFG))
    n_ijepa = sum(p.numel() for p in ijepa.build(ijepa.Config()).encoder.parameters())
    assert abs(n_mae - n_ijepa) / n_ijepa < 0.01  # MAE has a cls token and a frozen sin-cos pos_embed, I-JEPA none
