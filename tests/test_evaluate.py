"""evaluate: the common protocol, one checkpoint in, one JSON of raw metrics out.

Fast tests: a random ResNet-18 at 32 px, a tiny dataset under tmp_path, two fake corruptions.
"""

import math
import shutil
import zlib

import numpy as np
import pytest
import torch

from lejepa_kit import corrupt, data, models, runs
from lejepa_kit.metrics import probes
from lejepa_kit.evaluate import evaluate

RES, SIZE = 32, 40
CFG = {"dataset": "fake", "arch": "resnet18", "res": RES, "V": 2, "lamb": 0.02}
CLEAN_KEYS = {"linear", "knn", "test_lejepa", "test_inv", "test_sigreg", "rankme", "participation_ratio",
              "sigreg", "silhouette", "invariance_floor"}
CORRUPTED_KEYS = {"linear", "knn", "invariance", "sigreg", "cka_vs_clean"}


@pytest.fixture
def fake_data(tmp_path, monkeypatch):
    """300 train / 300 test images, 4 classes (test_loss needs a full batch of 256)."""
    root = tmp_path / "data" / "fake"
    root.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for split in ("train", "test"):
        np.save(root / f"{split}_x.npy", rng.integers(0, 256, (300, SIZE, SIZE, 3), dtype=np.uint8))
        np.save(root / f"{split}_y.npy", rng.integers(0, 4, 300))
    monkeypatch.setattr(data, "DATA", root.parent)


def noisy_test_set(dataset, corruption, severity):
    x = torch.from_numpy(np.load(data.DATA / dataset / "test_x.npy")).permute(0, 3, 1, 2)
    g = torch.Generator().manual_seed(zlib.crc32(f"{corruption}/{severity}".encode()))
    noise = torch.randint(-20 * severity, 20 * severity + 1, x.shape, generator=g)
    return (x.int() + noise).clamp(0, 255).to(torch.uint8).contiguous()


@pytest.fixture
def fake_corrupt(fake_data, monkeypatch):
    monkeypatch.setattr(corrupt, "SEEN", ("noise",), raising=False)
    monkeypatch.setattr(corrupt, "UNSEEN", ("blur",), raising=False)
    monkeypatch.setattr(corrupt, "TEST_SEED", 0, raising=False)
    monkeypatch.setattr(corrupt, "test_set", noisy_test_set, raising=False)


def make_run(tmp_path, name, seed=0):
    r = runs.Run(tmp_path / "exp_t", name)
    torch.manual_seed(seed)
    models.save(models.Encoder("resnet18", RES), CFG, r.ckpt)
    return r


@pytest.fixture
def run(tmp_path, fake_corrupt):
    return make_run(tmp_path, "p0_s0")


def test_writes_raw_metrics(run):
    out = evaluate(run)
    assert runs.read_json(run.eval_json) == out
    assert set(out["clean"]) == CLEAN_KEYS
    assert set(out["corrupted"]) == {"noise", "blur"}
    for c in ("noise", "blur"):
        assert set(out["corrupted"][c]) == {"1", "2", "3", "4", "5"}
        for s in out["corrupted"][c].values():
            assert set(s) == CORRUPTED_KEYS
    assert out["seen"] == ["noise"] and out["unseen"] == ["blur"] and out["test_seed"] == 0
    assert out["probe"] == probes.RECIPE
    assert out["checkpoint"] == str(run.ckpt) and out["ref"] is None
    assert set(out["git"]) == {"commit", "dirty"}
    numbers = list(out["clean"].values()) + [v for c in out["corrupted"].values() for s in c.values() for v in s.values()]
    assert all(isinstance(v, float) and math.isfinite(v) for v in numbers)


def test_probe_fitted_once_on_clean_train(run, monkeypatch):
    calls, real = [], probes.fit_linear
    monkeypatch.setattr(probes, "fit_linear", lambda f, y, **kw: calls.append(f.shape) or real(f, y, **kw))
    evaluate(run)
    assert calls == [(300, 512)]


def test_identity_corruption_changes_nothing(run, monkeypatch):
    """A 'corruption' that returns the clean test: same accuracy, invariance and CKA of 1."""
    monkeypatch.setattr(corrupt, "test_set",
                        lambda d, c, s: torch.from_numpy(np.load(data.DATA / d / "test_x.npy")).permute(0, 3, 1, 2))
    out = evaluate(run)
    for c in out["corrupted"].values():
        for s in c.values():
            assert s["linear"] == out["clean"]["linear"] and s["knn"] == out["clean"]["knn"]
            assert s["invariance"] == pytest.approx(1, abs=1e-5)
            assert s["cka_vs_clean"] == pytest.approx(1, abs=1e-5)
            assert s["sigreg"] == pytest.approx(out["clean"]["sigreg"], rel=1e-4)


def test_noise_moves_the_features(run):
    out = evaluate(run)
    noise = out["corrupted"]["noise"]
    assert noise["5"]["invariance"] < noise["1"]["invariance"] < 1
    assert out["clean"]["invariance_floor"] < noise["5"]["invariance"]


def test_skip_if_done(run, monkeypatch):
    first = evaluate(run)
    mtime = run.eval_json.stat().st_mtime_ns
    monkeypatch.setattr(models, "load", lambda *a, **k: pytest.fail("should not reload the checkpoint"))
    assert evaluate(run) == first
    assert run.eval_json.stat().st_mtime_ns == mtime


def test_force_recomputes_the_same(run):
    first = evaluate(run)
    second = evaluate(run, force=True)
    assert {k: v for k, v in second.items() if k != "git"} == {k: v for k, v in first.items() if k != "git"}


def test_clean_only_skips_the_corrupted_sets(run, monkeypatch):
    monkeypatch.setattr(corrupt, "test_set", lambda *a, **k: pytest.fail("corrupted test set loaded"))
    out = evaluate(run, clean_only=True)
    assert runs.read_json(run.eval_json) == out
    assert set(out) == {"git", "checkpoint", "ref", "probe", "clean"}
    assert set(out["clean"]) == CLEAN_KEYS


def test_clean_only_gives_the_same_clean_metrics(run):
    full = evaluate(run)
    assert evaluate(run, force=True, clean_only=True)["clean"] == full["clean"]


def test_diverged_run_is_not_evaluated(run, capsys):
    runs.write_json(run.train_json, {"diverged": True})
    assert evaluate(run) is None
    assert not run.eval_json.exists()
    assert "diverged" in capsys.readouterr().out


def test_missing_checkpoint_raises(tmp_path, fake_corrupt):
    r = runs.Run(tmp_path / "exp_t", "never_trained")
    with pytest.raises(FileNotFoundError):
        evaluate(r)
    assert not r.eval_json.exists()


def test_ref_adds_a_cka(run, tmp_path):
    other = make_run(tmp_path, "p0_s1", seed=1)
    out = evaluate(run, ref=other)
    assert out["ref"] == str(other.ckpt)
    assert 0 < out["clean"]["cka_vs_ref"] < 1


def test_ref_with_the_same_weights_gives_cka_one(run, tmp_path):
    twin = runs.Run(tmp_path / "exp_t", "twin")
    twin.dir.mkdir(parents=True)
    shutil.copy(run.ckpt, twin.ckpt)
    assert evaluate(run, ref=twin)["clean"]["cka_vs_ref"] == pytest.approx(1, abs=1e-5)


def test_ref_without_checkpoint_is_skipped(run, tmp_path):
    out = evaluate(run, ref=runs.Run(tmp_path / "exp_t", "missing"))
    assert "cka_vs_ref" not in out["clean"]


@pytest.mark.slow
def test_pilot_checkpoint(pilot_ckpt, tmp_path, monkeypatch):
    """Pilot ResNet-18 through the real protocol, one seen and one unseen corruption from the real cache."""
    monkeypatch.setattr(corrupt, "SEEN", ("gaussian_noise",))
    monkeypatch.setattr(corrupt, "UNSEEN", ("speckle_noise",))
    r = runs.Run(tmp_path / "exp_t", "pilot")
    r.dir.mkdir(parents=True)
    shutil.copy(pilot_ckpt, r.ckpt)
    out = evaluate(r)
    clean = out["clean"]
    assert clean["linear"] == pytest.approx(0.873, abs=0.005)
    assert clean["knn"] == pytest.approx(0.862, abs=0.003)
    assert clean["rankme"] == pytest.approx(234.48, abs=0.1)
    assert clean["test_lejepa"] == pytest.approx(0.168, rel=2e-3)
    assert 0.3 < clean["invariance_floor"] < 0.45
    for c in ("gaussian_noise", "speckle_noise"):
        acc = [out["corrupted"][c][str(s)]["linear"] for s in range(1, 6)]
        assert acc[-1] < acc[0] < clean["linear"]
