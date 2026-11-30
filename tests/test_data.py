"""data: loading the .npy datasets and the fixed-seed subsets.

subset() writes under data.DATA: those tests run on a tiny fake dataset in tmp_path, never on the real folder.
"""

import numpy as np
import pytest
import torch

from lejepa_kit import data


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """data.DATA -> tmp_path/data, holding 'fake': 50 train / 20 test images of 8x8, 5 classes, uint8 labels."""
    root = tmp_path / "data"
    d = root / "fake"
    d.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for split, n in (("train", 50), ("test", 20)):
        np.save(d / f"{split}_x.npy", rng.integers(0, 256, (n, 8, 8, 3), dtype=np.uint8))
        np.save(d / f"{split}_y.npy", (np.arange(n) % 5).astype(np.uint8))
    monkeypatch.setattr(data, "DATA", root)
    return d


# ---------- load, real Imagenette ----------

def test_imagenette_shapes_and_types(imagenette):
    d = imagenette
    assert d["train_x"].shape == (9469, 3, 160, 160)
    assert d["test_x"].shape == (3925, 3, 160, 160)
    assert d["train_y"].shape == (9469,) and d["test_y"].shape == (3925,)
    for k in ("train_x", "test_x"):
        assert d[k].dtype == torch.uint8 and d[k].is_cuda and d[k].is_contiguous()
    for k in ("train_y", "test_y"):
        assert d[k].dtype == torch.int64 and d[k].is_cuda
    assert d["num_classes"] == 10 and type(d["num_classes"]) is int


def test_imagenette_labels(imagenette):
    for k in ("train_y", "test_y"):
        y = imagenette[k]
        assert int(y.min()) == 0 and int(y.max()) == 9
        assert (torch.bincount(y, minlength=10) > 300).all()


def test_imagenette_channels_first(imagenette):
    """Pixel (c, h, w) of the tensor is pixel (h, w, c) of the stored HWC array."""
    raw = np.load(data.DATA / "imagenette" / "test_x.npy", mmap_mode="r")
    for i in (0, 1234, 3924):
        assert np.array_equal(imagenette["test_x"][i].cpu().numpy(), raw[i].transpose(2, 0, 1))


# ---------- load, fake dataset ----------

def test_load_cpu(fake):
    d = data.load("fake", device="cpu")
    assert d["train_x"].shape == (50, 3, 8, 8) and d["test_x"].shape == (20, 3, 8, 8)
    assert d["train_x"].device.type == "cpu" and d["train_y"].device.type == "cpu"
    assert d["train_x"].dtype == torch.uint8
    assert d["train_y"].dtype == torch.int64  # uint8 on disk
    assert d["num_classes"] == 5


def test_load_default_device_is_cuda(fake):
    d = data.load("fake")
    assert all(d[k].is_cuda for k in ("train_x", "train_y", "test_x", "test_y"))


def test_load_pixel_layout(fake):
    raw = np.load(fake / "train_x.npy")
    d = data.load("fake", device="cpu")
    assert np.array_equal(d["train_x"].numpy(), raw.transpose(0, 3, 1, 2))
    assert np.array_equal(d["test_y"].numpy(), np.load(fake / "test_y.npy"))


def test_load_missing_dataset(fake):
    with pytest.raises(FileNotFoundError):
        data.load("nope", device="cpu")


# ---------- subset ----------

def test_subset_sorted_unique_in_range(fake):
    idx = data.subset("fake", "train", 10, seed=0)
    assert idx.dtype == torch.int64 and idx.device.type == "cpu" and idx.shape == (10,)
    assert torch.equal(idx, idx.sort().values)
    assert len(idx.unique()) == 10
    assert 0 <= int(idx.min()) and int(idx.max()) < 50


def test_subset_uses_the_split_size(fake):
    assert int(data.subset("fake", "test", 15).max()) < 20
    assert torch.equal(data.subset("fake", "test", 20), torch.arange(20))  # n = size: every image once


def test_subset_saved_then_read_back(fake):
    idx = data.subset("fake", "train", 10, seed=3)
    path = fake / "subsets" / "train_n10_s3.npy"
    assert path.exists()
    assert np.array_equal(np.load(path), idx.numpy())
    np.save(path, np.arange(10) * 2)  # the next call must read the file, not draw again
    assert torch.equal(data.subset("fake", "train", 10, seed=3), torch.arange(10) * 2)


def test_subset_deterministic(fake):
    a = data.subset("fake", "train", 10, seed=0)
    (fake / "subsets" / "train_n10_s0.npy").unlink()
    np.random.seed(123)
    torch.manual_seed(123)  # global RNGs must not matter
    b = data.subset("fake", "train", 10, seed=0)
    assert torch.equal(a, b)


def test_subset_seeds_differ(fake):
    draws = [data.subset("fake", "train", 10, seed=s) for s in range(4)]
    for i in range(4):
        for j in range(i + 1, 4):
            assert not torch.equal(draws[i], draws[j])
    assert len(list((fake / "subsets").iterdir())) == 4


def test_subset_too_large(fake):
    with pytest.raises(ValueError):
        data.subset("fake", "test", 21)
