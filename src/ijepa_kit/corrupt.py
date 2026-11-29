"""Corruptions de Hendrycks & Dietterich, paramètres CIFAR de make_cifar_c.py. Seul le bruit gaussien est implémenté.

Bruit gaussien : x' = clip(x/255 + N(0, sigma), 0, 1) * 255, sortie uint8 par troncature (cf docs/DEFINITIONS.md).
Une RandomState par image, graine (seed, indice) : le résultat ne dépend pas de l'ordre ni de la fraction p.
"""
import numpy as np

SEVERITIES = {"gaussian_noise": [0.04, 0.06, 0.08, 0.09, 0.10]}


def gaussian_noise(x, severity: int, rng: np.random.RandomState) -> np.ndarray:
    c = SEVERITIES["gaussian_noise"][severity - 1]
    x = np.array(x) / 255.
    return np.clip(x + rng.normal(size=x.shape, scale=c), 0, 1) * 255


CORRUPTIONS = {"gaussian_noise": gaussian_noise}


def corrupt_images(x: np.ndarray, corruption: str, severity: int, seed: int, p: float = 1.0):
    """x : (N, H, W, 3) uint8. Corrompt une fraction p tirée avec `seed`. Retourne (copie corrompue, indices corrompus triés)."""
    fn = CORRUPTIONS[corruption]
    n = len(x)
    idx = np.arange(n) if p >= 1.0 else np.sort(np.random.RandomState(seed).permutation(n)[:int(round(p * n))])
    out = x.copy()
    for i in idx:
        out[i] = fn(x[i], severity, np.random.RandomState([seed, int(i)])).astype(np.uint8)
    return out, idx
