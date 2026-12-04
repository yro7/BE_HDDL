"""Where a corruption puts its energy in frequency: high for noise, low for fog or a brightness shift.

The perturbation is corrupted - clean, per pixel and channel, in [0, 1] units. Its 2-D power spectrum is summed over
images and channels, and summarized by the power-weighted mean radial frequency, in cycles per pixel (0 = a constant
offset, 0.5 = Nyquist; white noise on a square grid gives about 0.38), and by the share of power above a cutoff.
"""

import numpy as np
import torch


def power_spectrum(clean, corrupted, batch=256):
    """uint8 (N, C, H, W) pairs -> (summed power (H, W), radial frequency (H, W)), both float64 numpy."""
    assert clean.shape == corrupted.shape, (clean.shape, corrupted.shape)
    h, w = clean.shape[-2:]
    power = torch.zeros(h, w, dtype=torch.float64)
    for i in range(0, len(clean), batch):
        d = (torch.as_tensor(corrupted[i:i + batch]).double() - torch.as_tensor(clean[i:i + batch]).double()) / 255
        power += (torch.fft.fft2(d).abs() ** 2).sum((0, 1))
    fy, fx = np.meshgrid(np.fft.fftfreq(h), np.fft.fftfreq(w), indexing="ij")
    return power.numpy(), np.sqrt(fx ** 2 + fy ** 2)


def summary(clean, corrupted, cutoff=0.25):
    """-> {"mean_freq", "high_share", "rms"}: mean radial frequency of the perturbation power, share of that power
    above cutoff (cycles per pixel), and the perturbation's root mean square (how strong it is, in [0, 1] units)."""
    power, f = power_spectrum(clean, corrupted)
    total = power.sum()
    n = np.prod(clean.shape)
    if total == 0:
        return {"mean_freq": float("nan"), "high_share": float("nan"), "rms": 0.0}
    return {"mean_freq": float((f * power).sum() / total), "high_share": float(power[f > cutoff].sum() / total),
            "rms": float(np.sqrt(total / clean.shape[-1] / clean.shape[-2] / n))}
