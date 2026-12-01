"""viz.tsne on a random ResNet-18 at 32 px and a tiny dataset under tmp_path, corrupt.test_set faked."""

import re
import zlib

import numpy as np
import pytest
import torch
from threadpoolctl import threadpool_limits

from lejepa_kit import corrupt, data, models, runs, viz
from lejepa_kit.features import FeatureCache

RES, SIZE = 32, 40
CFG = {"dataset": "fake", "arch": "resnet18", "res": RES}
N, PERPLEXITY = 20, 10  # 40 points, a fraction of a second


@pytest.fixture(autouse=True)
def one_thread():
    """On a busy machine, the OpenMP t-SNE of 40 points takes 80 s with 8 threads, 0.5 s with one."""
    with threadpool_limits(1):
        yield


@pytest.fixture
def fake_data(tmp_path, monkeypatch):
    """Dataset "fake" (40 train, 48 test images) under tmp_path; data.subset writes there too."""
    root = tmp_path / "data" / "fake"
    root.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for split, n in (("train", 40), ("test", 48)):
        np.save(root / f"{split}_x.npy", rng.integers(0, 256, (n, SIZE, SIZE, 3), dtype=np.uint8))
        np.save(root / f"{split}_y.npy", rng.integers(0, 4, n))
    monkeypatch.setattr(data, "DATA", root.parent)


@pytest.fixture
def fake_corrupt(fake_data, monkeypatch):
    """corrupt.test_set: the clean test plus noise seeded by (corruption, severity)."""
    def test_set(dataset, corruption, severity):
        x = torch.from_numpy(np.load(data.DATA / dataset / "test_x.npy")).permute(0, 3, 1, 2)
        g = torch.Generator().manual_seed(zlib.crc32(f"{corruption}/{severity}".encode()))
        noise = torch.randint(-20 * severity, 20 * severity + 1, x.shape, generator=g)
        return (x.int() + noise).clamp(0, 255).to(torch.uint8).contiguous()

    monkeypatch.setattr(corrupt, "test_set", test_set, raising=False)
    monkeypatch.setattr(corrupt, "TEST_SEED", 0, raising=False)


@pytest.fixture
def run(tmp_path, fake_corrupt):
    r = runs.Run(tmp_path / "exp_test", "r0")
    torch.manual_seed(0)
    models.save(models.Encoder("resnet18", RES), CFG, r.ckpt)
    return r


@pytest.fixture
def tsne_calls(monkeypatch):
    """Records the TSNE arguments and input, still runs the real one."""
    calls, real = [], viz.TSNE

    class Recording:
        def __init__(self, **kw):
            self.kw = kw

        def fit_transform(self, x):
            calls.append((self.kw, x.copy()))
            return real(**self.kw).fit_transform(x)

    monkeypatch.setattr(viz, "TSNE", Recording)
    return calls


def test_json_written_and_returned(run, tmp_path):
    out = viz.tsne(run, "noise", 5, n=N, perplexity=PERPLEXITY)
    assert run.tsne_json.is_relative_to(tmp_path) and run.ckpt.is_relative_to(tmp_path)
    assert runs.read_json(run.tsne_json) == out
    assert {k: out[k] for k in ("corruption", "severity", "n", "perplexity", "metric", "seed", "checkpoint")} == {
        "corruption": "noise", "severity": 5, "n": N, "perplexity": PERPLEXITY, "metric": "cosine", "seed": 0,
        "checkpoint": str(run.ckpt)}


@pytest.mark.parametrize("seed", [0, 3])
def test_row_layout(run, tsne_calls, seed):
    """Rows: the n clean images, then the same n corrupted, in the order of idx."""
    out = viz.tsne(run, "noise", 5, n=N, perplexity=PERPLEXITY, seed=seed)
    idx = data.subset("fake", "test", N, seed)
    assert out["idx"] == idx.tolist()
    assert len(out["y"]) == len(out["condition"]) == len(out["xy"]) == 2 * N
    assert out["condition"] == ["clean"] * N + ["corrupted"] * N
    test_y = np.load(data.DATA / "fake" / "test_y.npy")
    assert out["y"] == np.tile(test_y[idx.numpy()], 2).tolist()

    (kw, x), = tsne_calls
    assert kw == {"perplexity": PERPLEXITY, "random_state": seed, "init": "pca", "metric": "cosine"}
    cache = FeatureCache(run.ckpt)
    clean, corrupted = cache("fake", "test")[idx.cuda()], cache("fake", "test", "noise", 5)[idx.cuda()]
    assert np.array_equal(x[:N], clean.cpu().numpy())
    assert np.array_equal(x[N:], corrupted.cpu().numpy())


def test_xy_rounded_to_3_decimals(run):
    out = viz.tsne(run, "noise", 5, n=N, perplexity=PERPLEXITY)
    xy = np.array(out["xy"])
    assert xy.shape == (2 * N, 2) and np.isfinite(xy).all()
    assert np.array_equal(xy, xy.round(3))
    assert not re.search(r"\d\.\d{4,}", run.tsne_json.read_text())  # no float32 noise in the file


def test_skip_if_done(run, monkeypatch):
    out = viz.tsne(run, "noise", 5, n=N, perplexity=PERPLEXITY)
    mtime = run.tsne_json.stat().st_mtime_ns

    def boom(*a, **kw):
        raise AssertionError("should not be called")

    monkeypatch.setattr(viz, "TSNE", boom)
    monkeypatch.setattr(viz, "FeatureCache", boom)
    assert viz.tsne(run, "noise", 5, n=N, perplexity=PERPLEXITY) == out
    assert run.tsne_json.stat().st_mtime_ns == mtime


def test_force_recomputes_identically(run, tsne_calls):
    out = viz.tsne(run, "noise", 5, n=N, perplexity=PERPLEXITY)
    again = viz.tsne(run, "noise", 5, n=N, perplexity=PERPLEXITY, force=True)
    assert len(tsne_calls) == 2
    assert again == out
    assert runs.read_json(run.tsne_json) == out


def test_reads_the_feature_cache(run, monkeypatch):
    """Features already extracted (by the evaluation) are not extracted again."""
    cache = FeatureCache(run.ckpt)
    cache("fake", "test")
    cache("fake", "test", "noise", 5)

    def boom(*a, **kw):
        raise AssertionError("should not be called")

    monkeypatch.setattr(FeatureCache, "extract", boom)
    monkeypatch.setattr(corrupt, "test_set", boom)
    monkeypatch.setattr(models, "load", boom)
    assert len(viz.tsne(run, "noise", 5, n=N, perplexity=PERPLEXITY)["xy"]) == 2 * N


def test_clean_only(run, tsne_calls):
    """Without a corruption: the n clean images, the corrupted test set is never built."""
    out = viz.tsne(run, n=N, perplexity=PERPLEXITY)
    idx = data.subset("fake", "test", N, 0)
    assert out["corruption"] is None and out["severity"] is None
    assert len(out["xy"]) == len(out["y"]) == N and out["condition"] == ["clean"] * N
    assert out["y"] == np.load(data.DATA / "fake" / "test_y.npy")[idx.numpy()].tolist()
    (kw, x), = tsne_calls
    assert np.array_equal(x, FeatureCache(run.ckpt)("fake", "test")[idx.cuda()].cpu().numpy())
    assert not FeatureCache(run.ckpt).path("fake", "test", "noise", 5).exists()
