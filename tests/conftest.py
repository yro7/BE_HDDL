"""Shared fixtures for the lejepa_kit tests.

  bash scripts/py.sh -m pytest tests              # fast suite
  bash scripts/py.sh -m pytest tests --runslow    # plus the slow ones (pilot checkpoint, minutes of GPU)

Tests never write to the real $HDDL_RUNS: every test gets its own under tmp_path.
"""

import os
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

PILOT_CKPT = (Path(os.environ.get("HDDL_RUNS", ROOT / ".scratch" / "runs"))
              / "exp_0_pilote" / "imagenette_resnet18_r128_e200_s0" / "model.pt")


def pytest_addoption(parser):
    parser.addoption("--runslow", action="store_true", help="also run the tests marked slow")


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: needs the pilot checkpoint or minutes of GPU, skipped by default")


def pytest_collection_modifyitems(config, items):
    skips = []
    if not config.getoption("--runslow"):
        skips.append(("slow", pytest.mark.skip(reason="slow, use --runslow")))
    if not torch.cuda.is_available():
        skips.append(("", pytest.mark.skip(reason="no cuda")))
    for item in items:
        for keyword, mark in skips:
            if not keyword or keyword in item.keywords:
                item.add_marker(mark)


@pytest.fixture(autouse=True)
def tmp_runs(tmp_path, monkeypatch):
    """$HDDL_RUNS for this test only. runs.Run reads it when it is built."""
    path = tmp_path / "runs"
    monkeypatch.setenv("HDDL_RUNS", str(path))
    return path


@pytest.fixture(scope="session")
def pilot_ckpt():
    """ResNet-18, Imagenette 128 px, 200 epochs, seed 0. Pilot: linear 0.873, kNN 0.862, RankMe 234."""
    if not PILOT_CKPT.exists():
        pytest.skip(f"{PILOT_CKPT} missing")
    return PILOT_CKPT


@pytest.fixture(scope="session")
def imagenette():
    from lejepa_kit import data
    if not (data.DATA / "imagenette" / "train_x.npy").exists():
        pytest.skip("imagenette not on disk")
    return data.load("imagenette")


@pytest.fixture(scope="session")
def pilot_feats(pilot_ckpt, imagenette):
    """Clean train / test features of the pilot checkpoint, extracted directly (no FeatureCache)."""
    from lejepa_kit import augment, models
    net, cfg = models.load(pilot_ckpt)

    @torch.no_grad()
    def extract(x):
        out = []
        for i in range(0, len(x), 1024):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out.append(net.features(augment.to_eval(x[i:i + 1024], cfg["res"]))[0].float())
        return torch.cat(out)

    return {"train": extract(imagenette["train_x"]), "test": extract(imagenette["test_x"]),
            "train_y": imagenette["train_y"], "test_y": imagenette["test_y"]}
