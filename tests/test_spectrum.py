"""metrics/spectrum.py on perturbations whose spectrum is known."""

import numpy as np
import pytest

from ssl_kit.metrics import spectrum

H = W = 64


def clean(n=8):
    return np.full((n, 3, H, W), 100.0)


def test_white_noise_spreads_over_all_frequencies():
    """Mean distance to the centre of the [-0.5, 0.5)^2 square: about 0.383."""
    x = clean()
    noisy = x + np.random.default_rng(0).normal(0, 10, x.shape)
    s = spectrum.summary(x, noisy)
    assert s["mean_freq"] == pytest.approx(0.383, abs=0.01)
    assert s["high_share"] == pytest.approx(1 - np.pi * 0.25 ** 2, abs=0.02)  # power outside the disc of radius 0.25
    assert s["rms"] == pytest.approx(10 / 255, rel=0.02)


def test_constant_offset_is_all_at_zero_frequency():
    s = spectrum.summary(clean(), clean() + 20)
    assert s["mean_freq"] == pytest.approx(0, abs=1e-12)
    assert s["high_share"] == 0
    assert s["rms"] == pytest.approx(20 / 255)


@pytest.mark.parametrize("k", [2, 8, 24])
def test_sinusoid_sits_at_its_frequency(k):
    x = clean()
    wave = 30 * np.sin(2 * np.pi * k * np.arange(W) / W)
    s = spectrum.summary(x, x + wave)
    assert s["mean_freq"] == pytest.approx(k / W)
    assert s["high_share"] == pytest.approx(1.0 if k / W > 0.25 else 0.0, abs=1e-12)


def test_no_perturbation():
    s = spectrum.summary(clean(), clean())
    assert np.isnan(s["mean_freq"]) and s["rms"] == 0
