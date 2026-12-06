"""FeatureCache: lazy loading, disk cache, stale checkpoints, keys.

Fast tests use a random ResNet-18 at 32 px and a tiny dataset written under tmp_path.
corrupt.test_set is faked: the real one is slow and not needed to test the cache.
"""

import os
import shutil
import zlib

import numpy as np
import pytest
import torch

from ssl_kit import augment, corrupt, data, features, models
from ssl_kit.features import FeatureCache

RES, SIZE = 32, 40  # SIZE != RES so that to_eval resizes
CFG = {"dataset": "fake", "arch": "resnet18", "res": RES}


@pytest.fixture
def fake_data(tmp_path, monkeypatch):
    """Dataset "fake" (40 train, 48 test images) under tmp_path, data.DATA pointing to it. Returns the data.load calls."""
    root = tmp_path / "data" / "fake"
    root.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for split, n in (("train", 40), ("test", 48)):
        np.save(root / f"{split}_x.npy", rng.integers(0, 256, (n, SIZE, SIZE, 3), dtype=np.uint8))
        np.save(root / f"{split}_y.npy", rng.integers(0, 4, n))
    monkeypatch.setattr(data, "DATA", root.parent)
    calls, real = [], data.load
    monkeypatch.setattr(data, "load", lambda dataset, device="cuda": calls.append(dataset) or real(dataset, device))
    return calls


@pytest.fixture
def fake_corrupt(fake_data, monkeypatch):
    """corrupt.test_set: the clean test plus noise seeded by (corruption, severity, TEST_SEED). Returns its calls."""
    calls = []

    def test_set(dataset, corruption, severity):
        calls.append((corruption, severity, corrupt.TEST_SEED))
        x = torch.from_numpy(np.load(data.DATA / dataset / "test_x.npy")).permute(0, 3, 1, 2)
        g = torch.Generator().manual_seed(zlib.crc32(f"{corruption}/{severity}/{corrupt.TEST_SEED}".encode()))
        noise = torch.randint(-20 * severity, 20 * severity + 1, x.shape, generator=g)
        return (x.int() + noise).clamp(0, 255).to(torch.uint8).contiguous()

    monkeypatch.setattr(corrupt, "test_set", test_set, raising=False)
    monkeypatch.setattr(corrupt, "TEST_SEED", 0, raising=False)
    return calls


def save_net(path, seed=0, **extra):
    torch.manual_seed(seed)
    net = models.Encoder("resnet18", RES)
    models.save(net, {**CFG, **extra}, path)
    return net


@pytest.fixture
def ckpt(tmp_path):
    path = tmp_path / "r0" / "model.pt"
    save_net(path)
    return path


@pytest.fixture
def n_extract(monkeypatch):
    """Counts the calls to FeatureCache.extract."""
    calls, real = [], FeatureCache.extract
    monkeypatch.setattr(FeatureCache, "extract", lambda self, x: calls.append(len(x)) or real(self, x))
    return calls


def forbid(monkeypatch, *targets):
    def boom(*a, **kw):
        raise AssertionError("should not be called")
    for obj, name in targets:
        monkeypatch.setattr(obj, name, boom)


@torch.no_grad()
def direct(net, x):
    """Reference extraction, in one batch."""
    net.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return net.features(augment.to_eval(x.cuda(), RES))[0].float()


def test_cfg_without_building_the_net(ckpt, monkeypatch):
    forbid(monkeypatch, (models, "load"))
    cache = FeatureCache(ckpt)
    assert cache.cfg == CFG
    assert cache._net is None


def test_net_loaded_lazily_on_first_miss(ckpt, fake_data, monkeypatch):
    loads, real = [], models.load
    monkeypatch.setattr(models, "load", lambda path: loads.append(path) or real(path))
    cache = FeatureCache(ckpt)
    assert loads == [] and fake_data == []
    cache("fake", "test")
    cache("fake", "train")
    cache("fake", "test")
    assert loads == [ckpt]
    assert fake_data == ["fake"]  # data.load once per instance

    again = FeatureCache(ckpt)
    again("fake", "train")
    again("fake", "test")
    assert loads == [ckpt] and fake_data == ["fake"]  # all hits: neither the net nor the data


@pytest.mark.parametrize("training", [True, False])
def test_given_net_used_in_eval_and_mode_restored(ckpt, fake_data, monkeypatch, training):
    net, _ = models.load(ckpt)
    forbid(monkeypatch, (models, "load"))
    net.train(training)
    feat = FeatureCache(ckpt, net=net)("fake", "test")
    assert net.training == training
    x = data.load("fake")["test_x"]
    assert torch.equal(feat, direct(net, x))  # in train mode BatchNorm would use batch stats


def test_matches_direct_extraction(ckpt, fake_data):
    cache = FeatureCache(ckpt)
    net, _ = models.load(ckpt)
    ds = data.load("fake")
    for split, n in (("train", 40), ("test", 48)):
        feat = cache("fake", split)
        assert feat.shape == (n, net.feat_dim)
        assert feat.dtype == torch.float32 and feat.is_cuda
        assert torch.equal(feat, direct(net, ds[f"{split}_x"]))


def test_batches_match_one_pass(ckpt, fake_data, monkeypatch):
    monkeypatch.setattr(features, "BS", 16)  # 48 test images: 3 batches
    feat = FeatureCache(ckpt)("fake", "test")
    net, _ = models.load(ckpt)
    torch.testing.assert_close(feat, direct(net, data.load("fake")["test_x"]), rtol=1e-2, atol=1e-2)


def test_stored_in_net_dtype_returned_as_float32(ckpt, fake_data):
    cache = FeatureCache(ckpt)
    feat = cache("fake", "test")
    stored = torch.load(cache.path("fake", "test"), weights_only=True)["feat"]
    assert stored.dtype == torch.bfloat16  # ResNet output under bf16 autocast
    assert feat.dtype == torch.float32 and feat.is_cuda
    assert torch.equal(stored.cuda().float(), feat)  # lossless


def test_hit_returns_same_values_without_extraction(ckpt, fake_corrupt, monkeypatch):
    cache = FeatureCache(ckpt)
    first = [cache("fake", "test"), cache("fake", "test", "noise", 3)]
    forbid(monkeypatch, (FeatureCache, "extract"), (models, "load"), (data, "load"), (corrupt, "test_set"))
    again = FeatureCache(ckpt)
    assert torch.equal(again("fake", "test"), first[0])
    assert torch.equal(again("fake", "test", "noise", 3), first[1])


def test_cached_never_extracts(ckpt, fake_data, n_extract):
    cache = FeatureCache(ckpt)
    assert cache.cached("fake", "test") is None  # a miss returns None
    feat = cache("fake", "test")
    assert torch.equal(cache.cached("fake", "test"), feat)
    st = os.stat(ckpt)
    os.utime(ckpt, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    assert cache.cached("fake", "test") is None  # stale
    assert len(n_extract) == 1


def test_cached_trusts_features_copied_without_their_checkpoint(ckpt, fake_data, tmp_path):
    feat = FeatureCache(ckpt)("fake", "test")
    elsewhere = tmp_path / "elsewhere" / "model.pt"  # never written: only the features are copied
    shutil.copytree(ckpt.parent / "features", elsewhere.parent / "features")
    got = FeatureCache(elsewhere).cached("fake", "test", device="cpu")
    assert got.device.type == "cpu" and torch.equal(got, feat.cpu())


def test_labels_follow_the_features_row_order(ckpt, fake_data):
    """The local split's labels, unless the copied features brought their own (another machine's row order)."""
    cache = FeatureCache(ckpt)
    local = np.load(data.DATA / "fake" / "test_y.npy")
    assert torch.equal(cache.labels("fake", "test"), torch.from_numpy(local).long())
    cache.dir.mkdir(parents=True, exist_ok=True)
    np.save(cache.dir / "fake_test_y.npy", local[::-1].copy())
    assert torch.equal(cache.labels("fake", "test"), torch.from_numpy(local[::-1].copy()).long())
    assert torch.equal(cache.labels("fake", "train"), torch.from_numpy(np.load(data.DATA / "fake" / "train_y.npy")).long())


def test_touched_checkpoint_recomputes(ckpt, fake_data, n_extract):
    cache = FeatureCache(ckpt)
    feat = cache("fake", "test")
    st = os.stat(ckpt)
    os.utime(ckpt, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    assert torch.equal(cache("fake", "test"), feat)
    assert len(n_extract) == 2
    cache("fake", "test")
    assert len(n_extract) == 2  # fresh again


def test_resized_checkpoint_recomputes(ckpt, fake_data, n_extract):
    """Same mtime, new weights and a different size: still stale."""
    feat = FeatureCache(ckpt)("fake", "test")
    st = os.stat(ckpt)
    save_net(ckpt, seed=1, note="x" * 1000)
    os.utime(ckpt, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert os.stat(ckpt).st_size != st.st_size
    new = FeatureCache(ckpt)("fake", "test")
    assert len(n_extract) == 2
    assert not torch.equal(new, feat)


def test_key_separation(ckpt, fake_corrupt, n_extract):
    cache = FeatureCache(ckpt)
    keys = [("fake", "test"), ("fake", "test", "noise", 1), ("fake", "test", "noise", 5),
            ("fake", "test", "blur", 1)]
    feats = [cache(*k) for k in keys]
    corrupt.TEST_SEED = 1
    keys.append(("fake", "test", "noise", 1))
    feats.append(cache(*keys[-1]))

    assert len(n_extract) == 5
    assert fake_corrupt == [("noise", 1, 0), ("noise", 5, 0), ("blur", 1, 0), ("noise", 1, 1)]
    names = sorted(p.name for p in cache.dir.iterdir())
    assert names == ["fake_test.pt", "fake_test_blur_1_seed0.pt", "fake_test_noise_1_seed0.pt",
                     "fake_test_noise_1_seed1.pt", "fake_test_noise_5_seed0.pt"]
    for i in range(len(feats)):
        for j in range(i):
            assert not torch.equal(feats[i], feats[j]), (keys[i], keys[j])


def test_cache_folder_per_checkpoint(ckpt):
    epoch = ckpt.with_name("model_e100.pt")
    assert FeatureCache(ckpt).path("fake", "train") == ckpt.parent / "features" / "model" / "fake_train.pt"
    assert FeatureCache(epoch).path("fake", "train") == ckpt.parent / "features" / "model_e100" / "fake_train.pt"


def test_corrupted_matches_direct_extraction(ckpt, fake_corrupt):
    feat = FeatureCache(ckpt)("fake", "test", "noise", 2)
    net, _ = models.load(ckpt)
    x = corrupt.test_set("fake", "noise", 2)  # on CPU, the cache moves it batch by batch
    assert feat.shape == (48, net.feat_dim) and feat.is_cuda
    assert torch.equal(feat, direct(net, x))


@pytest.mark.parametrize("split", ["train", "val"])
def test_corruption_only_on_test_split(ckpt, fake_corrupt, split):
    cache = FeatureCache(ckpt)
    with pytest.raises(ValueError):
        cache("fake", split, "noise", 1)
    assert fake_corrupt == [] and not cache.dir.exists()


def test_atomic_write(ckpt, fake_data, monkeypatch):
    cache = FeatureCache(ckpt)
    path = cache.path("fake", "test")

    def crash(obj, f):  # dies halfway through the write
        open(f, "wb").write(b"half")
        raise OSError("disk full")

    with monkeypatch.context() as m, pytest.raises(OSError):
        m.setattr(features.torch, "save", crash)
        cache("fake", "test")
    assert not path.exists()  # no half file that would count as cached

    cache("fake", "train")
    cache("fake", "test")
    assert sorted(p.name for p in cache.dir.iterdir()) == ["fake_test.pt", "fake_train.pt"]  # no .tmp left


# ---- slow: the pilot checkpoint on the real Imagenette


@pytest.fixture(scope="module")
def pilot_cache(pilot_ckpt, tmp_path_factory):
    ckpt = tmp_path_factory.mktemp("pilot") / "model.pt"
    shutil.copy(pilot_ckpt, ckpt)
    return FeatureCache(ckpt)


@pytest.mark.slow
def test_pilot_cached_features_match_direct(pilot_cache, pilot_feats):
    for split in ("train", "test"):
        torch.testing.assert_close(pilot_cache("imagenette", split), pilot_feats[split])
    from_disk = FeatureCache(pilot_cache.ckpt)("imagenette", "test")
    torch.testing.assert_close(from_disk, pilot_feats["test"])
