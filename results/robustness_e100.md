# Robustesse (sonde linéaire, référence = I-JEPA propre moyenné sur e100_clean_s0)

Valeurs en %, moyenne +- écart-type sur les seeds du groupe (pas d'écart-type si une seule seed).
CE < 100 : plus robuste que la référence. La référence n'est pas à 100 pour chaque seed, seulement en moyenne.

| Modèle (corruption vue) | seeds | acc. propre | chute relative gaussien s5 | mCE vu | mCE non vu | RelmCE vu | RelmCE non vu | mCE validation (4) | RelmCE validation (4) |
|---|---|---|---|---|---|---|---|---|---|
| clean (aucune) | 1 | 59.3 | 37.2 | n/a | 100.0 | n/a | 100.0 | 100.0 | 100.0 |
| gaussian (gaussian_noise) | 1 | 54.9 | 17.1 | 90.1 | 106.2 | 33.4 | 83.4 | 103.2 | 70.7 |
| defocus (defocus_blur) | 1 | 59.6 | 31.5 | 101.8 | 99.4 | 124.9 | 105.7 | 99.6 | 104.7 |
| fog (fog) | 1 | 60.0 | 33.0 | 96.1 | 99.9 | 90.9 | 120.5 | 99.2 | 109.8 |

Corruptions exclues du Relative mCE (excès d'erreur de la référence < 2 points) : aucune.

## CE par corruption (moyenne sur les seeds)

| Corruption | clean | gaussian | defocus | fog |
|---|---|---|---|---|
| gaussian_noise | 100.0 | 90.1 | 96.2 | 96.4 |
| shot_noise | 100.0 | 93.5 | 98.6 | 95.9 |
| impulse_noise | 100.0 | 92.9 | 94.3 | 85.9 |
| defocus_blur | 100.0 | 109.6 | 101.8 | 104.7 |
| glass_blur | 100.0 | 107.3 | 102.0 | 104.8 |
| motion_blur | 100.0 | 108.3 | 104.0 | 106.7 |
| zoom_blur | 100.0 | 108.3 | 101.4 | 104.2 |
| snow | 100.0 | 105.0 | 99.2 | 100.0 |
| frost | 100.0 | 107.0 | 100.7 | 102.6 |
| fog | 100.0 | 109.7 | 97.6 | 96.1 |
| brightness | 100.0 | 110.1 | 99.8 | 97.6 |
| contrast | 100.0 | 111.4 | 97.1 | 96.6 |
| elastic_transform | 100.0 | 109.0 | 99.8 | 102.9 |
| pixelate | 100.0 | 109.6 | 100.1 | 102.7 |
| jpeg_compression | 100.0 | 105.8 | 100.8 | 98.1 |
| speckle_noise (validation) | 100.0 | 93.1 | 99.2 | 94.6 |
| gaussian_blur (validation) | 100.0 | 108.9 | 103.0 | 106.1 |
| spatter (validation) | 100.0 | 106.7 | 101.2 | 101.0 |
| saturate (validation) | 100.0 | 104.3 | 95.0 | 95.1 |

## Accuracy par sévérité, bruit gaussien (moyenne sur les seeds)

| Modèle | s1 | s2 | s3 | s4 | s5 |
|---|---|---|---|---|---|
| clean | 53.9 | 49.0 | 43.2 | 39.3 | 37.3 |
| gaussian | 54.2 | 52.5 | 50.2 | 47.5 | 45.6 |
| defocus | 54.1 | 50.0 | 45.6 | 42.7 | 40.8 |
| fog | 55.0 | 49.9 | 45.2 | 42.3 | 40.2 |
