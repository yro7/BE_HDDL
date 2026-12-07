"""corrupt.py: draws, the 19 corruptions, per-image seeding, the train and test caches.

Fast tests run on tiny synthetic images with a private cache (tmp_path), never the real one.
Slow tests only read the real cache on $HDDL_SCRATCH/corrupt (train_and_evaluate_on_corruptions must have generated it).
"""

import hashlib
import json
import multiprocessing

import numpy as np
import pytest
import torch

from ssl_kit import _imagecorruptions, corrupt, data

ALL = corrupt.SEEN + corrupt.UNSEEN
N_TRAIN, N_TEST = 9469, 3925  # Imagenette


def images(n, size=64, seed=0):
    """Colour gradients plus a bit of texture: every corruption visibly changes them."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size] / size
    base = np.stack([xx, yy, (xx + yy) / 2], -1)
    x = base[None] * rng.uniform(100, 255, (n, 1, 1, 3)) + rng.normal(0, 10, (n, size, size, 3))
    return np.clip(x, 0, 255).astype(np.uint8)


def nchw(x, device="cuda"):
    return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous().to(device)


def cached_files(sub):
    d = corrupt.CACHE / sub
    return sorted(d.iterdir()) if d.exists() else []


def no_compute(monkeypatch):
    """From now on, any corruption work fails the test: what follows must come from the cache."""
    def boom(*a, **k):
        raise AssertionError("cache miss")
    monkeypatch.setattr(corrupt, "_run", boom)


@pytest.fixture(scope="module", autouse=True)
def fast_pools():
    """Under pytest the forkserver does not preload __main__: without this, every pool re-imports torch."""
    multiprocessing.set_forkserver_preload(["ssl_kit.corrupt"])


@pytest.fixture(autouse=True)
def private_cache(request, tmp_path, monkeypatch):
    """Fast tests get their own cache and data dirs, only the slow ones see the real ones."""
    if "slow" not in request.keywords:
        monkeypatch.setattr(corrupt, "CACHE", tmp_path / "corrupt")
        monkeypatch.setattr(data, "DATA", tmp_path / "data")


@pytest.fixture
def fake_dataset():
    """A 'fake' dataset on disk with 5 test images of 64 px, in the data/ layout."""
    x = images(5, seed=1)
    d = data.DATA / "fake"
    d.mkdir(parents=True)
    np.save(d / "test_x.npy", x)
    np.save(d / "test_y.npy", np.arange(5))
    return x


# names

def test_names_match_the_paper_split():
    assert corrupt.SEEN == tuple(_imagecorruptions.get_corruption_names("common"))
    assert corrupt.UNSEEN == tuple(_imagecorruptions.get_corruption_names("validation"))


# draw

def test_draw_is_json_native():
    d = corrupt.draw(100, 0.3, corrupt.SEEN, seed=0)
    assert json.loads(json.dumps(d)) == d
    for v in d.values():
        assert type(v) in (int, float, str, list)
        if type(v) is list:
            assert all(type(e) in (int, str) for e in v)


def test_draw_is_deterministic():
    assert corrupt.draw(500, 0.25, corrupt.SEEN, seed=3) == corrupt.draw(500, 0.25, corrupt.SEEN, seed=3)
    assert corrupt.draw(500, 0.25, corrupt.SEEN, seed=3) != corrupt.draw(500, 0.25, corrupt.SEEN, seed=4)


def test_draw_of_exp1_did_not_move():
    """Pins a train draw: a numpy or code change here would silently change the corrupted train set."""
    d = corrupt.draw(N_TRAIN, 0.25, ["gaussian_noise"], seed=0, severities=[3])
    assert d["idx"][:5] == [1, 4, 12, 17, 27]
    assert hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest() == \
        "80a8640ba7a2a0e14a8426fb2e604ea116cbe2e7"


def test_draw_is_nested_across_p():
    ds = [corrupt.draw(1000, p, corrupt.SEEN, seed=0) for p in (0.1, 0.25, 0.5, 1)]
    for small, big in zip(ds, ds[1:]):
        how = dict(zip(big["idx"], zip(big["corruption"], big["severity"])))
        for i, c, s in zip(small["idx"], small["corruption"], small["severity"]):
            assert how[i] == (c, s)


def test_draw_extremes():
    d0 = corrupt.draw(50, 0, corrupt.SEEN, seed=0)
    assert d0["idx"] == d0["corruption"] == d0["severity"] == []
    d1 = corrupt.draw(50, 1, corrupt.SEEN, seed=0)
    assert d1["idx"] == list(range(50)) and len(d1["corruption"]) == len(d1["severity"]) == 50


def test_draw_fields():
    names = ("fog", "snow", "pixelate")
    d = corrupt.draw(1000, 0.3, names, seed=1)
    assert (d["n"], d["p"], d["seed"], d["corruptions"]) == (1000, 0.3, 1, list(names))
    assert len(d["idx"]) == len(d["corruption"]) == len(d["severity"]) == 300
    assert d["idx"] == sorted(set(d["idx"])) and 0 <= d["idx"][0] and d["idx"][-1] < 1000
    assert set(d["corruption"]) == set(names)
    assert set(d["severity"]) == {1, 2, 3, 4, 5}


def test_draw_one_corruption_one_severity():
    d = corrupt.draw(1000, 0.5, ["fog"], seed=0, severities=[3])
    assert len(d["idx"]) == 500
    assert set(d["corruption"]) == {"fog"} and set(d["severity"]) == {3}
    assert json.loads(json.dumps(d)) == d


def test_draw_same_images_whatever_the_corruption():
    """At a given p, every (corruption, severity) corrupts the same images."""
    a = corrupt.draw(1000, 0.25, ["fog"], seed=0, severities=[1])
    b = corrupt.draw(1000, 0.25, ["gaussian_noise"], seed=0, severities=[5])
    assert a["idx"] == b["idx"] == corrupt.draw(1000, 0.25, corrupt.SEEN, seed=0)["idx"]


# the corruptions themselves

@pytest.mark.parametrize("severity", [1, 5])
@pytest.mark.parametrize("name", ALL)
def test_corruption_runs(name, severity):
    """Each corruption keeps shape and dtype and changes the image (guards the numpy 2 patches)."""
    for i, img in enumerate(images(2)):
        y = corrupt.one(img, name, severity, 0, i, "test")
        assert y.dtype == np.uint8 and y.shape == img.shape
        assert not np.array_equal(y, img)


@pytest.mark.parametrize("name", ALL)
def test_same_image_twice_same_bytes(name):
    img = images(1)[0]
    assert np.array_equal(corrupt.one(img, name, 3, 0, 7, "test"), corrupt.one(img, name, 3, 0, 7, "test"))


def test_seed_index_and_split_all_matter():
    img = images(1)[0]
    ref = corrupt.one(img, "gaussian_noise", 3, 0, 7, "test")
    for args in [(1, 7, "test"), (0, 8, "test"), (0, 7, "train")]:
        assert not np.array_equal(corrupt.one(img, "gaussian_noise", 3, *args), ref)


def test_output_does_not_depend_on_workers():
    x = images(24)
    rng = np.random.default_rng(0)
    names = [str(c) for c in rng.choice(ALL, len(x))]
    sev = [int(s) for s in rng.integers(1, 6, len(x))]
    ids = range(100, 100 + len(x))
    one = corrupt._run(x, names, sev, ids, 0, "test", workers=1)
    four = corrupt._run(x, names, sev, ids, 0, "test", workers=4)
    assert np.array_equal(one, four)
    alone = np.stack([corrupt.one(img, c, s, 0, i, "test") for img, c, s, i in zip(x, names, sev, ids)])
    assert np.array_equal(one, alone)


# apply

def test_apply_empty_draw_is_a_no_op():
    x = nchw(images(4))
    assert corrupt.apply(x, corrupt.draw(4, 0, corrupt.SEEN, seed=0)) is x
    assert not corrupt.CACHE.exists()


def test_apply_changes_only_the_drawn_images():
    clean = images(10)
    x = nchw(clean)
    d = corrupt.draw(10, 0.4, corrupt.SEEN, seed=0)
    out = corrupt.apply(x, d)
    assert out.shape == x.shape and out.dtype == torch.uint8 and out.device == x.device
    assert torch.equal(x, nchw(clean))  # input untouched
    for i in range(10):
        if i in d["idx"]:
            j = d["idx"].index(i)
            ref = corrupt.one(clean[i], d["corruption"][j], d["severity"][j], 0, i, "train")
            assert torch.equal(out[i].permute(1, 2, 0).cpu(), torch.from_numpy(ref))
        else:
            assert torch.equal(out[i], x[i])


def test_apply_cache_hit(monkeypatch):
    x = nchw(images(10))
    d = corrupt.draw(10, 0.5, corrupt.SEEN, seed=0)
    first = corrupt.apply(x, d)
    files = cached_files("train")
    assert len(files) == 1 and files[0].name.startswith("p0.5_s0_")
    no_compute(monkeypatch)
    assert torch.equal(corrupt.apply(x, d), first)
    assert torch.equal(corrupt.apply(x.cpu(), d).cuda(), first)  # same key on any device
    assert cached_files("train") == files


def test_apply_key_changes_with_draw_or_x():
    clean = images(10)
    x = nchw(clean)
    d = corrupt.draw(10, 0.5, corrupt.SEEN, seed=0)
    corrupt.apply(x, d)
    corrupt.apply(x, corrupt.draw(10, 0.5, corrupt.SEEN, seed=1))
    assert len(cached_files("train")) == 2
    x2 = x.clone()
    x2[3, 1, 20, 20] += 1  # one pixel: every byte is in the hashed sample at this size
    corrupt.apply(x2, d)
    corrupt.apply(nchw(images(10, size=48)), corrupt.draw(10, 0.5, corrupt.SEEN, seed=0))
    assert len(cached_files("train")) == 4


# test_set

def test_test_set_writes_then_reads_the_cache(fake_dataset, monkeypatch):
    x = corrupt.test_set("fake", "fog", 2)
    assert x.shape == (5, 3, 64, 64) and x.dtype == torch.uint8 and x.device.type == "cpu"
    path = corrupt.CACHE / "fake" / "test" / "fog_2.npy"
    assert np.array_equal(np.load(path), x.permute(0, 2, 3, 1).numpy())
    no_compute(monkeypatch)
    assert torch.equal(corrupt.test_set("fake", "fog", 2), x)


def test_test_set_keeps_the_order(fake_dataset):
    x = corrupt.test_set("fake", "shot_noise", 4)
    for i, img in enumerate(fake_dataset):
        ref = corrupt.one(img, "shot_noise", 4, corrupt.TEST_SEED, i, "test")
        assert np.array_equal(x[i].permute(1, 2, 0).numpy(), ref)


def test_test_set_every_corruption(fake_dataset):
    for name in ALL:
        x = corrupt.test_set("fake", name, 3)
        assert x.shape == (5, 3, 64, 64) and x.dtype == torch.uint8
    assert len(cached_files("fake/test")) == len(ALL)


# the real cache, read-only

@pytest.mark.slow
def test_real_test_sets_complete():
    """95 files of the right shape, and the first image of each matches a fresh recompute."""
    img = np.load(data.DATA / "imagenette" / "test_x.npy", mmap_mode="r")[0].copy()
    for name in ALL:
        for s in range(1, 6):
            x = np.load(corrupt.CACHE / "imagenette" / "test" / f"{name}_{s}.npy", mmap_mode="r")
            assert x.shape == (N_TEST, 160, 160, 3) and x.dtype == np.uint8
            assert np.array_equal(x[0], corrupt.one(img, name, s, corrupt.TEST_SEED, 0, "test"))
    assert not list(corrupt.CACHE.rglob("*.tmp"))  # no half-written file left behind


@pytest.mark.slow
def test_real_test_set_reads_the_cache(monkeypatch):
    no_compute(monkeypatch)
    x = corrupt.test_set("imagenette", "fog", 5)
    assert x.shape == (N_TEST, 3, 160, 160) and x.dtype == torch.uint8 and x.device.type == "cpu"


@pytest.mark.slow
@pytest.mark.parametrize("severity", (1, 3, 5))
@pytest.mark.parametrize("corruption", ("gaussian_noise", "impulse_noise", "fog", "contrast"))
def test_real_train_sets_match_their_draws(imagenette, corruption, severity):
    """The corrupted train sets of train_and_evaluate_on_corruptions, nested across p."""
    x = imagenette["train_x"]
    ps, rows = (0.25, 0.5, 1), {}
    for p in ps:
        d = corrupt.draw(len(x), p, [corruption], seed=0, severities=[severity])
        path = corrupt.CACHE / "train" / f"p{p:g}_s0_{corrupt._key(x, d)}.npy"
        a = np.load(path, mmap_mode="r")
        assert a.shape == (len(d["idx"]), 160, 160, 3) and a.dtype == np.uint8
        rows[p] = dict(zip(d["idx"], a))
        j = len(d["idx"]) // 2  # one image recomputed from scratch
        i = d["idx"][j]
        img = x[i].permute(1, 2, 0).cpu().numpy()
        assert np.array_equal(a[j], corrupt.one(img, corruption, severity, 0, i, "train"))
    for small, big in zip(ps, ps[1:]):
        assert all(np.array_equal(v, rows[big][i]) for i, v in rows[small].items())


@pytest.mark.slow
def test_real_apply_reads_the_cache(imagenette, monkeypatch):
    no_compute(monkeypatch)
    x = imagenette["train_x"]
    d = corrupt.draw(len(x), 0.25, ["fog"], seed=0, severities=[3])
    out = corrupt.apply(x, d)
    changed = (out != x).flatten(1).any(1).nonzero().flatten().tolist()
    assert changed == d["idx"] and out.device == x.device and out.dtype == torch.uint8
