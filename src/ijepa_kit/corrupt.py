"""Corruptions de Hendrycks & Dietterich, paramètres CIFAR de make_cifar_c.py (hendrycks/robustness), portées sans modifier la formule.

Portées : bruit gaussien, shot, impulse ; flou defocus, glass, zoom ; fog, brightness, contrast ; elastic, pixelate, jpeg.
Non portées : motion_blur et snow (nécessitent ImageMagick/Wand) et frost (nécessite des images de givre), plus les 4 corruptions de validation.
Les bibliothèques sont plus récentes que celles qui ont produit CIFAR-10-C (numpy 2, scikit-image 0.26) : `multichannel` devient `channel_axis`.

Bruit gaussien : x' = clip(x/255 + N(0, sigma), 0, 1) * 255, sortie uint8 par troncature (cf docs/DEFINITIONS.md).
Une RandomState par image, graine (seed, indice) : le résultat ne dépend pas de l'ordre ni de la fraction p.
Les corruptions écrites avec np.random global ont leur graine fixée depuis cette RandomState au début de l'appel.
"""
from io import BytesIO
from multiprocessing import Pool

import cv2
import numpy as np
import skimage as sk
from PIL import Image
from scipy.ndimage import map_coordinates
from scipy.ndimage import zoom as scizoom
from skimage.filters import gaussian

SEVERITIES = {"gaussian_noise": [0.04, 0.06, 0.08, 0.09, 0.10]}
PARAMS = {  # paramètre par sévérité, pour meta.json
    "gaussian_noise": SEVERITIES["gaussian_noise"],
    "shot_noise": [500, 250, 100, 75, 50],
    "impulse_noise": [.01, .02, .03, .05, .07],
    "defocus_blur": [(0.3, 0.4), (0.4, 0.5), (0.5, 0.6), (1, 0.2), (1.5, 0.1)],
    "glass_blur": [(0.05, 1, 1), (0.25, 1, 1), (0.4, 1, 1), (0.25, 1, 2), (0.4, 1, 2)],
    "zoom_blur": [(1, 1.05), (1, 1.10), (1, 1.15), (1, 1.20), (1, 1.25)],  # (début, fin) de la plage de zoom, pas 0.01
    "fog": [(.2, 3), (.5, 3), (0.75, 2.5), (1, 2), (1.5, 1.75)],
    "brightness": [.05, .1, .15, .2, .3],
    "contrast": [.75, .5, .4, .3, 0.15],
    "elastic_transform": [(0, 0, 0.08), (0.05, 0.2, 0.07), (0.08, 0.06, 0.06), (0.1, 0.04, 0.05), (0.1, 0.03, 0.03)],  # fractions de 32
    "pixelate": [0.95, 0.9, 0.85, 0.75, 0.65],
    "jpeg_compression": [80, 65, 58, 50, 40],
}


def _seed_global(rng):
    np.random.seed(rng.randint(2 ** 31 - 1))


# ---------- aides (make_cifar_c.py) ----------
def disk(radius, alias_blur=0.1, dtype=np.float32):
    if radius <= 8:
        L = np.arange(-8, 8 + 1)
        ksize = (3, 3)
    else:
        L = np.arange(-radius, radius + 1)
        ksize = (5, 5)
    X, Y = np.meshgrid(L, L)
    aliased_disk = np.array((X ** 2 + Y ** 2) <= radius ** 2, dtype=dtype)
    aliased_disk /= np.sum(aliased_disk)
    return cv2.GaussianBlur(aliased_disk, ksize=ksize, sigmaX=alias_blur)


def plasma_fractal(mapsize=32, wibbledecay=3):
    assert (mapsize & (mapsize - 1) == 0)
    maparray = np.empty((mapsize, mapsize), dtype=np.float64)
    maparray[0, 0] = 0
    stepsize = mapsize
    wibble = 100

    def wibbledmean(array):
        return array / 4 + wibble * np.random.uniform(-wibble, wibble, array.shape)

    def fillsquares():
        cornerref = maparray[0:mapsize:stepsize, 0:mapsize:stepsize]
        squareaccum = cornerref + np.roll(cornerref, shift=-1, axis=0)
        squareaccum += np.roll(squareaccum, shift=-1, axis=1)
        maparray[stepsize // 2:mapsize:stepsize, stepsize // 2:mapsize:stepsize] = wibbledmean(squareaccum)

    def filldiamonds():
        mapsize = maparray.shape[0]
        drgrid = maparray[stepsize // 2:mapsize:stepsize, stepsize // 2:mapsize:stepsize]
        ulgrid = maparray[0:mapsize:stepsize, 0:mapsize:stepsize]
        ldrsum = drgrid + np.roll(drgrid, 1, axis=0)
        lulsum = ulgrid + np.roll(ulgrid, -1, axis=1)
        ltsum = ldrsum + lulsum
        maparray[0:mapsize:stepsize, stepsize // 2:mapsize:stepsize] = wibbledmean(ltsum)
        tdrsum = drgrid + np.roll(drgrid, 1, axis=1)
        tulsum = ulgrid + np.roll(ulgrid, -1, axis=0)
        ttsum = tdrsum + tulsum
        maparray[stepsize // 2:mapsize:stepsize, 0:mapsize:stepsize] = wibbledmean(ttsum)

    while stepsize >= 2:
        fillsquares()
        filldiamonds()
        stepsize //= 2
        wibble /= wibbledecay
    maparray -= maparray.min()
    return maparray / maparray.max()


def clipped_zoom(img, zoom_factor):
    h = img.shape[0]
    ch = int(np.ceil(h / zoom_factor))
    top = (h - ch) // 2
    img = scizoom(img[top:top + ch, top:top + ch], (zoom_factor, zoom_factor, 1), order=1)
    trim_top = (img.shape[0] - h) // 2
    return img[trim_top:trim_top + h, trim_top:trim_top + h]


# ---------- corruptions ; x est une image PIL ----------
def gaussian_noise(x, severity: int, rng: np.random.RandomState) -> np.ndarray:
    c = SEVERITIES["gaussian_noise"][severity - 1]
    x = np.array(x) / 255.
    return np.clip(x + rng.normal(size=x.shape, scale=c), 0, 1) * 255


def shot_noise(x, severity, rng):
    c = PARAMS["shot_noise"][severity - 1]
    x = np.array(x) / 255.
    return np.clip(rng.poisson(x * c) / c, 0, 1) * 255


def impulse_noise(x, severity, rng):
    c = PARAMS["impulse_noise"][severity - 1]
    x = sk.util.random_noise(np.array(x) / 255., mode='s&p', amount=c, rng=int(rng.randint(2 ** 31 - 1)))
    return np.clip(x, 0, 1) * 255


def defocus_blur(x, severity, rng):
    c = PARAMS["defocus_blur"][severity - 1]
    x = np.array(x) / 255.
    kernel = disk(radius=c[0], alias_blur=c[1])
    channels = [cv2.filter2D(x[:, :, d], -1, kernel) for d in range(3)]
    return np.clip(np.array(channels).transpose((1, 2, 0)), 0, 1) * 255


def glass_blur(x, severity, rng):
    c = PARAMS["glass_blur"][severity - 1]
    x = np.uint8(gaussian(np.array(x) / 255., sigma=c[0], channel_axis=-1) * 255)
    for i in range(c[2]):
        for h in range(32 - c[1], c[1], -1):
            for w in range(32 - c[1], c[1], -1):
                dx, dy = rng.randint(-c[1], c[1], size=(2,))
                h_prime, w_prime = h + dy, w + dx
                # comme le code officiel : l'affectation de vues numpy copie un pixel au lieu de les échanger (pour rester comparable à CIFAR-10-C)
                x[h, w], x[h_prime, w_prime] = x[h_prime, w_prime], x[h, w]
    return np.clip(gaussian(x / 255., sigma=c[0], channel_axis=-1), 0, 1) * 255


def zoom_blur(x, severity, rng):
    c = [np.arange(1, 1.06, 0.01), np.arange(1, 1.11, 0.01), np.arange(1, 1.16, 0.01),
         np.arange(1, 1.21, 0.01), np.arange(1, 1.26, 0.01)][severity - 1]
    x = (np.array(x) / 255.).astype(np.float32)
    out = np.zeros_like(x)
    for zoom_factor in c:
        out += clipped_zoom(x, zoom_factor)
    x = (x + out) / (len(c) + 1)
    return np.clip(x, 0, 1) * 255


def fog(x, severity, rng):
    _seed_global(rng)
    c = PARAMS["fog"][severity - 1]
    x = np.array(x) / 255.
    max_val = x.max()
    x += c[0] * plasma_fractal(wibbledecay=c[1])[:32, :32][..., np.newaxis]
    return np.clip(x * max_val / (max_val + c[0]), 0, 1) * 255


def contrast(x, severity, rng):
    c = PARAMS["contrast"][severity - 1]
    x = np.array(x) / 255.
    means = np.mean(x, axis=(0, 1), keepdims=True)
    return np.clip((x - means) * c + means, 0, 1) * 255


def brightness(x, severity, rng):
    c = PARAMS["brightness"][severity - 1]
    x = sk.color.rgb2hsv(np.array(x) / 255.)
    x[:, :, 2] = np.clip(x[:, :, 2] + c, 0, 1)
    return np.clip(sk.color.hsv2rgb(x), 0, 1) * 255


def jpeg_compression(x, severity, rng):
    c = PARAMS["jpeg_compression"][severity - 1]
    output = BytesIO()
    x.save(output, 'JPEG', quality=c)
    return np.array(Image.open(output))


def pixelate(x, severity, rng):
    c = PARAMS["pixelate"][severity - 1]
    x = x.resize((int(32 * c), int(32 * c)), Image.BOX)
    return np.array(x.resize((32, 32), Image.BOX))


def elastic_transform(image, severity, rng):
    _seed_global(rng)
    IMSIZE = 32
    c = [(IMSIZE * a, IMSIZE * b, IMSIZE * d) for a, b, d in PARAMS["elastic_transform"]][severity - 1]
    image = np.array(image, dtype=np.float32) / 255.
    shape = image.shape
    shape_size = shape[:2]
    center_square = np.float32(shape_size) // 2
    square_size = min(shape_size) // 3
    pts1 = np.float32([center_square + square_size,
                       [center_square[0] + square_size, center_square[1] - square_size],
                       center_square - square_size])
    pts2 = pts1 + np.random.uniform(-c[2], c[2], size=pts1.shape).astype(np.float32)
    M = cv2.getAffineTransform(pts1, pts2)
    image = cv2.warpAffine(image, M, shape_size[::-1], borderMode=cv2.BORDER_REFLECT_101)
    dx = (gaussian(np.random.uniform(-1, 1, size=shape[:2]), c[1], mode='reflect', truncate=3) * c[0]).astype(np.float32)
    dy = (gaussian(np.random.uniform(-1, 1, size=shape[:2]), c[1], mode='reflect', truncate=3) * c[0]).astype(np.float32)
    dx, dy = dx[..., np.newaxis], dy[..., np.newaxis]
    x, y, z = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]), np.arange(shape[2]))
    indices = np.reshape(y + dy, (-1, 1)), np.reshape(x + dx, (-1, 1)), np.reshape(z, (-1, 1))
    return np.clip(map_coordinates(image, indices, order=1, mode='reflect').reshape(shape), 0, 1) * 255


CORRUPTIONS = {f.__name__: f for f in [gaussian_noise, shot_noise, impulse_noise, defocus_blur, glass_blur, zoom_blur, fog,
                                       brightness, contrast, elastic_transform, pixelate, jpeg_compression]}


def param_of(corruption: str, severity: int):
    p = PARAMS[corruption][severity - 1]
    return list(p) if isinstance(p, tuple) else p


def corrupt_one(args):
    x, corruption, severity, seed, i = args
    return np.uint8(CORRUPTIONS[corruption](Image.fromarray(x), severity, np.random.RandomState([seed, int(i)])))


def corrupt_images(x: np.ndarray, corruption: str, severity: int, seed: int, p: float = 1.0, workers: int = 1):
    """x : (N, H, W, 3) uint8. Corrompt une fraction p tirée avec `seed`. Retourne (copie corrompue, indices corrompus triés)."""
    n = len(x)
    idx = np.arange(n) if p >= 1.0 else np.sort(np.random.RandomState(seed).permutation(n)[:int(round(p * n))])
    out = x.copy()
    jobs = [(x[i], corruption, severity, seed, i) for i in idx]
    if workers > 1:
        with Pool(workers) as pool:
            res = pool.map(corrupt_one, jobs, chunksize=500)
    else:
        res = [corrupt_one(j) for j in jobs]
    for i, r in zip(idx, res):
        out[i] = r
    return out, idx
