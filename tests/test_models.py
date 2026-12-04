"""models: backbones, Encoder, parameter count, save / load."""

from dataclasses import asdict, dataclass

import pytest
import torch
import torch.nn as nn

from ssl_kit import models


@dataclass
class Cfg:
    arch: str = "resnet18"
    res: int = 32
    patch: int | None = None
    proj_dim: int = 8
    lamb: float = 0.02
    save_epochs: tuple = (25, 50)


def _build(*args, **kw):
    """build_backbone with the weights initialized on the GPU (much faster than on a busy CPU)."""
    with torch.device("cuda"):
        return models.build_backbone(*args, **kw)


def _encoder(*args, **kw):
    with torch.device("cuda"):
        return models.Encoder(*args, **kw)


def _last_map(m, res):
    """Spatial size of the layer4 output for one res x res image."""
    out = []
    h = m.layer4.register_forward_hook(lambda mod, i, o: out.append(o.shape[2:]))
    with torch.no_grad():
        m.eval()(torch.zeros(1, 3, res, res, device="cuda"))
    h.remove()
    return tuple(out[0])


# ---------- build_backbone ----------

def test_resnet18_standard_stem_at_128():
    m, dim = _build("resnet18", 128)
    assert dim == 512
    assert m.conv1.kernel_size == (7, 7) and m.conv1.stride == (2, 2)
    assert isinstance(m.maxpool, nn.MaxPool2d)
    assert isinstance(m.fc, nn.Identity)
    assert _last_map(m, 128) == (4, 4)
    with torch.no_grad():
        assert m(torch.randn(2, 3, 128, 128, device="cuda")).shape == (2, 512)


def test_resnet18_cifar_stem_at_32():
    m, dim = _build("resnet18", 32)
    assert dim == 512
    assert m.conv1.kernel_size == (3, 3) and m.conv1.stride == (1, 1) and m.conv1.padding == (1, 1)
    assert m.conv1.bias is None
    assert isinstance(m.maxpool, nn.Identity)
    assert isinstance(m.fc, nn.Identity)
    assert _last_map(m, 32) == (4, 4)  # 32 -> 16 -> 8 -> 4, no early downsampling
    with torch.no_grad():
        assert m(torch.randn(2, 3, 32, 32, device="cuda")).shape == (2, 512)


@pytest.mark.parametrize("res, cifar", [(32, True), (64, True), (96, False), (160, False)])
def test_stem_switch_at_64(res, cifar):
    m, _ = _build("resnet18", res)
    assert isinstance(m.maxpool, nn.Identity) == cifar


def test_resnet50_dim():
    m, dim = _build("resnet50", 128)
    assert dim == 2048 and isinstance(m.fc, nn.Identity)


def test_vit_tiny():
    m, dim = _build("vit_tiny", 32, patch=4)
    assert dim == 192
    with torch.no_grad():
        assert m.eval()(torch.randn(2, 3, 32, 32, device="cuda")).shape == (2, 192)


def test_unknown_arch():
    with pytest.raises((AttributeError, KeyError)):
        _build("resnet7", 128)


# ---------- Encoder ----------

@pytest.fixture(scope="module")
def enc128():
    return _encoder("resnet18", 128)


def test_encoder_features_shapes(enc128):
    feat, emb = enc128.features(torch.randn(4, 3, 128, 128, device="cuda"))
    assert feat.shape == (4, 512) and emb.shape == (4, 512)


def test_encoder_forward_shapes(enc128):
    feat, emb, proj = enc128.train()(torch.randn(4, 3, 3, 128, 128, device="cuda"))
    assert feat.shape == (12, 512) and emb.shape == (12, 512)
    assert proj.shape == (3, 4, 16)  # (V, N, K)


def test_encoder_proj_dim():
    net = _encoder("resnet18", 32, proj_dim=8)
    _, _, proj = net(torch.randn(2, 4, 3, 32, 32, device="cuda"))
    assert proj.shape == (4, 2, 8)


def test_encoder_resnet50_head_maps_to_512():
    net = _encoder("resnet50", 32)
    assert net.feat_dim == 2048 and net.head.in_features == 2048 and net.head.out_features == 512


@pytest.fixture
def no_tf32(monkeypatch):
    """Full fp32 on GPU, so a batch and a single image give the same numbers."""
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    prev = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    yield
    torch.set_float32_matmul_precision(prev)


def test_forward_keeps_view_order(no_tf32):
    """proj[v, n] is view v of image n."""
    net = _encoder("resnet18", 32).eval()  # eval: BatchNorm does not mix the samples
    views = torch.randn(2, 3, 3, 32, 32, device="cuda")
    with torch.no_grad():
        feat, emb, proj = net(views)
        for n in range(2):
            for v in range(3):
                f, e = net.features(views[n, v:v + 1])
                torch.testing.assert_close(feat[n * 3 + v], f[0], rtol=1e-4, atol=1e-5)
                torch.testing.assert_close(emb[n * 3 + v], e[0], rtol=1e-4, atol=1e-5)
                torch.testing.assert_close(proj[v, n], net.proj(e)[0], rtol=1e-4, atol=1e-5)


# ---------- count_params ----------

def test_count_params_resnet18():
    assert models.count_params(_build("resnet18", 128)[0]) == 11_176_512
    assert models.count_params(_build("resnet18", 32)[0]) == 11_168_832  # 3x3 stem


def test_count_params_encoder(enc128):
    assert models.count_params(enc128.backbone) == 11_176_512
    assert models.count_params(enc128.head) == 512 * 512 + 512
    assert models.count_params(enc128.proj) == 5_287_952
    assert models.count_params(enc128) == 16_727_120


def test_count_params_skips_buffers():
    bn = nn.BatchNorm1d(10)  # 20 parameters, 3 buffers
    assert models.count_params(bn) == 20


# ---------- save / load ----------

def _trained_net(proj_dim=8):
    """Small Encoder whose BatchNorm running stats moved away from their init."""
    net = _encoder("resnet18", 32, proj_dim=proj_dim)
    with torch.no_grad():
        net.train()(torch.rand(4, 2, 3, 32, 32, device="cuda") * 3)
    return net


def _outputs(net, x):
    with torch.no_grad():
        return net(x)


def test_save_load_round_trip(tmp_path):
    net = _trained_net()
    path = tmp_path / "a" / "b" / "model.pt"
    models.save(net, {"arch": "resnet18", "res": 32, "patch": None, "proj_dim": 8}, path)
    assert path.exists()

    net2, cfg = models.load(path)
    assert cfg == {"arch": "resnet18", "res": 32, "patch": None, "proj_dim": 8}
    assert not any(m.training for m in net2.modules())
    assert all(t.is_cuda for t in net2.state_dict().values())
    torch.testing.assert_close(net2.state_dict(), net.state_dict(), rtol=0, atol=0)

    x = torch.randn(3, 2, 3, 32, 32, device="cuda")
    for a, b in zip(_outputs(net.eval(), x), _outputs(net2, x)):
        torch.testing.assert_close(a, b)


def test_load_on_cpu(tmp_path):
    models.save(_trained_net(), {"arch": "resnet18", "res": 32, "proj_dim": 8}, tmp_path / "model.pt")
    net, _ = models.load(tmp_path / "model.pt", device="cpu")
    assert all(t.device.type == "cpu" for t in net.state_dict().values())


# The loads below build their Encoder under torch.device("cuda") only to skip the slow CPU init.

def test_save_dataclass_config(tmp_path):
    net, cfg = _trained_net(), Cfg()
    models.save(net, cfg, tmp_path / "model.pt")
    raw = torch.load(tmp_path / "model.pt", map_location="cpu", weights_only=False)
    assert type(raw["config"]) is dict and raw["config"] == asdict(cfg)
    with torch.device("cuda"):
        net2, cfg2 = models.load(tmp_path / "model.pt")
    assert cfg2 == asdict(cfg)
    torch.testing.assert_close(net2.state_dict(), net.state_dict(), rtol=0, atol=0)


def test_load_defaults(tmp_path):
    """Without patch / proj_dim in the config: patch None, proj_dim 16."""
    models.save(_encoder("resnet18", 32), {"arch": "resnet18", "res": 32}, tmp_path / "model.pt")
    with torch.device("cuda"):
        net, _ = models.load(tmp_path / "model.pt")
    assert net.proj[-2].out_features == 16


def test_load_rejects_mismatched_config(tmp_path):
    models.save(_trained_net(proj_dim=8), {"arch": "resnet18", "res": 32, "proj_dim": 16}, tmp_path / "model.pt")
    with pytest.raises(RuntimeError), torch.device("cuda"):
        models.load(tmp_path / "model.pt")


# ---------- pilot checkpoint ----------

@pytest.mark.slow
def test_load_pilot_checkpoint(pilot_ckpt, imagenette, tmp_path):
    from ssl_kit import augment

    net, cfg = models.load(pilot_ckpt)
    assert cfg["arch"] == "resnet18" and cfg["res"] == 128 and cfg["proj_dim"] == 16
    assert not net.training and next(net.parameters()).is_cuda
    assert models.count_params(net.backbone) == cfg["params_backbone"] == 11_176_512
    assert models.count_params(net) == cfg["params_total"]

    # the weights are the trained ones: 1-NN on a few thousand images is far above a random network
    g = torch.Generator().manual_seed(0)
    tr = torch.randperm(9469, generator=g)[:3000].cuda()
    te = torch.randperm(3925, generator=g)[:1000].cuda()

    @torch.no_grad()
    def feats(x):
        f = torch.cat([net.features(augment.to_eval(x[i:i + 500], 128))[0] for i in range(0, len(x), 500)])
        return nn.functional.normalize(f, dim=1)

    ftr, fte = feats(imagenette["train_x"][tr]), feats(imagenette["test_x"][te])
    assert torch.isfinite(ftr).all()
    pred = imagenette["train_y"][tr][(fte @ ftr.T).argmax(1)]
    acc = (pred == imagenette["test_y"][te]).float().mean().item()
    assert acc > 0.6, acc

    # a re-saved pilot gives the same features
    models.save(net, cfg, tmp_path / "model.pt")
    net2, cfg2 = models.load(tmp_path / "model.pt")
    assert cfg2 == cfg
    x = augment.to_eval(imagenette["test_x"][:16], 128)
    with torch.no_grad():
        torch.testing.assert_close(net.features(x)[0], net2.features(x)[0])


# Adapter (public pretrained models), on CPU and without download: random weights


def test_adapter_reads_out_the_mean_patch_token():
    torch.manual_seed(0)
    net = models.Adapter("deit_tiny_patch16_224", pretrained=False).eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        feat, emb = net.features(x)
        tokens = net.backbone.forward_features(x)
    assert net.backbone.num_prefix_tokens == 1 and feat.shape == (2, 192) and emb is feat
    torch.testing.assert_close(feat, tokens[:, 1:].mean(1))


def test_adapter_loads_the_given_key_of_a_ddp_checkpoint(tmp_path):
    """The official I-JEPA format: encoder and target_encoder under 'module.'; the Adapter takes the one asked."""
    import timm
    torch.manual_seed(0)
    enc, tgt = (timm.create_model("deit_tiny_patch16_224", num_classes=0) for _ in range(2))
    torch.save({k: {"module." + n: v for n, v in m.state_dict().items()} for k, m in
                (("encoder", enc), ("target_encoder", tgt))}, tmp_path / "ckpt.pth.tar")
    net = models.Adapter("deit_tiny_patch16_224", tmp_path / "ckpt.pth.tar", "target_encoder")
    for k, v in net.backbone.state_dict().items():
        torch.testing.assert_close(v, tgt.state_dict()[k], rtol=0, atol=0)


def test_adapter_refuses_another_normalization():
    with pytest.raises(AssertionError):
        models.Adapter("vit_tiny_patch16_224.augreg_in21k", pretrained=False)  # mean 0.5, not ImageNet's


def test_save_pretrained_and_load(tmp_path):
    models.save_pretrained(tmp_path / "model.pt", "deit_tiny_patch16_224", 224, "imagenette", pretrained=False)
    net, cfg = models.load(tmp_path / "model.pt", device="cpu")
    assert cfg["method"] == "pretrained" and cfg["res"] == 224 and cfg["dataset"] == "imagenette"
    assert isinstance(net, models.Adapter) and not net.training
    assert net.features(torch.randn(1, 3, 224, 224))[0].shape == (1, 192)
