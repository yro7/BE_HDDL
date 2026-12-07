"""MAE against the official code (facebookresearch/mae, copied in ssl_kit/_mae).

The model is the official file. What is ours, and tested here against the official models_mae.py / lr_sched.py /
main_pretrain.py: the build, the loss with a given mask, the lr schedule, the weight decay groups, the read-out
(mean of the encoder patch tokens), the save / load.
"""

from types import SimpleNamespace

import pytest
import torch

from ssl_kit import mae, models
from ssl_kit._mae import models_mae
from ssl_kit._mae.lr_sched import adjust_learning_rate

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
    from ssl_kit import ijepa
    n_mae = mae.count_encoder(mae.build(CFG))
    n_ijepa = sum(p.numel() for p in ijepa.build(ijepa.Config()).encoder.parameters())
    assert abs(n_mae - n_ijepa) / n_ijepa < 0.01  # MAE has a cls token and a frozen sin-cos pos_embed, I-JEPA none


# latent target (mae_latent), on CPU: the mirror of I-JEPA's pixel target

LAT = mae.Config(target="latent")


def test_latent_target_changes_only_the_last_layer():
    """Same seed: same encoder and decoder as MAE but the output layer, and the EMA copy starts as the encoder."""
    torch.manual_seed(0)
    a = mae.build(CFG).state_dict()
    torch.manual_seed(0)
    b = mae.build(LAT).state_dict()
    assert {k for k in b if not k.startswith("target.")} == a.keys()
    for k in a:
        if k.startswith("mae.decoder_pred."):
            assert b[k].shape[0] == 384
        else:
            torch.testing.assert_close(a[k], b[k], rtol=0, atol=0)
    for k in (k for k in b if k.startswith("target.")):
        torch.testing.assert_close(b[k], b["mae." + k[len("target."):]], rtol=0, atol=0)


def test_latent_target_is_the_layernormed_encoder_tokens():
    """At init the EMA copy is the encoder: the target is the official encoder on the whole image (no masking,
    tokens put back in order), after LayerNorm, and the loss the official masked mean squared error."""
    torch.manual_seed(0)
    net = mae.build(LAT)
    x = torch.randn(4, 3, CFG.res, CFG.res)
    torch.manual_seed(1)
    ours, feat = net.loss(x, CFG.mask_ratio)
    m = net.mae
    with torch.no_grad():
        tokens, _, ids = m.forward_encoder(x, mask_ratio=0.0)
        h = torch.gather(tokens[:, 1:], 1, ids.unsqueeze(-1).expand(-1, -1, tokens.size(-1)))
        h = torch.nn.functional.layer_norm(h, (h.size(-1),))
    torch.manual_seed(1)
    latent, mask, ids_restore = m.forward_encoder(x, CFG.mask_ratio)
    pred = m.forward_decoder(latent, ids_restore)
    theirs = (((pred - h) ** 2).mean(-1) * mask).sum() / mask.sum()
    torch.testing.assert_close(ours, theirs, rtol=1e-4, atol=1e-6)
    assert feat.shape == (4, 384) and not feat.requires_grad


def test_latent_target_gradients_skip_the_ema_copy():
    torch.manual_seed(0)
    net = mae.build(LAT)
    net.loss(torch.randn(2, 3, CFG.res, CFG.res), CFG.mask_ratio)[0].backward()
    assert all(p.grad is None for p in net.target.parameters())
    assert net.mae.blocks[0].attn.qkv.weight.grad is not None and net.mae.decoder_pred.weight.grad is not None
    ema = {id(p) for p in net.target.parameters()}
    assert not any(id(p) in ema for g in mae.param_groups(net, CFG.wd) for p in g["params"])


def test_update_target_is_an_ema_of_the_encoder():
    torch.manual_seed(0)
    net = mae.build(LAT)
    t0 = net.target.blocks[3].mlp.fc1.weight.clone()
    with torch.no_grad():
        for p in net.mae.parameters():
            p.add_(1.0)
    net.update_target(0.9)
    torch.testing.assert_close(net.target.blocks[3].mlp.fc1.weight, 0.9 * t0 + 0.1 * net.mae.blocks[3].mlp.fc1.weight)
    torch.testing.assert_close(net.target.pos_embed, net.mae.pos_embed - 1.0)  # frozen sin-cos: not averaged
    before = {k: v.clone() for k, v in net.target.state_dict().items()}
    net.update_target(1.0)
    for k, v in net.target.state_dict().items():
        torch.testing.assert_close(v, before[k], rtol=0, atol=0)


def test_latent_target_reads_the_ema_copy():
    torch.manual_seed(0)
    net = mae.build(LAT)
    x = torch.randn(2, 3, CFG.res, CFG.res)
    torch.manual_seed(1)
    before = net.loss(x, CFG.mask_ratio)[0]
    with torch.no_grad():
        for p in net.target.parameters():
            p.add_(torch.randn_like(p))
    torch.manual_seed(1)
    assert not torch.allclose(before, net.loss(x, CFG.mask_ratio)[0])


def test_save_load_latent_target(tmp_path):
    torch.manual_seed(0)
    net = mae.build(LAT).eval()
    models.save(net, LAT, tmp_path / "model.pt")
    loaded, cfg = models.load(tmp_path / "model.pt", device="cpu")
    assert cfg["target"] == "latent" and loaded.latent
    torch.testing.assert_close(loaded.state_dict(), net.state_dict(), rtol=0, atol=0)
    assert mae.count_encoder(loaded) == mae.count_encoder(mae.build(CFG))


def test_checkpoints_without_target_load_as_mae(tmp_path):
    """The MAE checkpoints of train_and_evaluate_on_corruptions predate the target field."""
    from dataclasses import asdict
    cfg = asdict(CFG)
    del cfg["target"], cfg["ema"]
    torch.save({"config": cfg, "net": mae.build(CFG).state_dict()}, tmp_path / "model.pt")
    loaded, _ = models.load(tmp_path / "model.pt", device="cpu")
    assert not loaded.latent and not hasattr(loaded, "target")
