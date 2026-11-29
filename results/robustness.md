# Robustesse (sonde linéaire, référence = I-JEPA propre moyenné sur baseline_clean_s0, baseline_clean_s1, baseline_clean_s2)

Valeurs en %, moyenne +- écart-type sur les seeds du groupe (pas d'écart-type si une seule seed).
CE < 100 : plus robuste que la référence. La référence n'est pas à 100 pour chaque seed, seulement en moyenne.

| Modèle (corruption vue) | seeds | acc. propre | chute relative gaussien s5 | mCE vu | mCE non vu | RelmCE vu | RelmCE non vu | mCE validation (4) | RelmCE validation (4) |
|---|---|---|---|---|---|---|---|---|---|
| baseline (aucune) | 3 | 70.9 +- 0.7 | 75.8 +- 5.0 | n/a | 100.0 +- 0.8 | n/a | 100.0 +- 5.4 | 100.0 +- 1.4 | 100.0 +- 6.1 |
| noisy_gaussian_s5 (gaussian_noise) | 1 | 65.6 | 24.3 | 57.3 | 108.7 | 19.2 | 92.4 | 100.6 | 78.9 |

Corruptions exclues du Relative mCE (excès d'erreur de la référence < 2 points) : aucune.

## CE par corruption (moyenne sur les seeds)

| Corruption | baseline | noisy_gaussian_s5 |
|---|---|---|
| gaussian_noise | 100.0 +- 5.7 | 57.3 |
| shot_noise | 100.0 +- 6.2 | 60.9 |
| impulse_noise | 100.0 +- 4.2 | 82.1 |
| defocus_blur | 100.0 +- 1.1 | 120.2 |
| glass_blur | 100.0 +- 0.8 | 111.8 |
| motion_blur | 100.0 +- 0.8 | 119.2 |
| zoom_blur | 100.0 +- 0.6 | 121.3 |
| snow | 100.0 +- 2.4 | 110.9 |
| frost | 100.0 +- 0.9 | 107.6 |
| fog | 100.0 +- 2.1 | 127.2 |
| brightness | 100.0 +- 2.0 | 113.0 |
| contrast | 100.0 +- 2.3 | 121.6 |
| elastic_transform | 100.0 +- 0.8 | 119.3 |
| pixelate | 100.0 +- 1.1 | 113.5 |
| jpeg_compression | 100.0 +- 1.0 | 92.8 |
| speckle_noise (validation) | 100.0 +- 6.2 | 66.3 |
| gaussian_blur (validation) | 100.0 +- 1.2 | 119.8 |
| spatter (validation) | 100.0 +- 1.7 | 116.0 |
| saturate (validation) | 100.0 +- 1.4 | 100.4 |

## Accuracy par sévérité, bruit gaussien (moyenne sur les seeds)

| Modèle | s1 | s2 | s3 | s4 | s5 |
|---|---|---|---|---|---|
| baseline | 38.9 | 27.1 | 20.2 | 18.5 | 17.1 |
| noisy_gaussian_s5 | 64.2 | 60.7 | 56.0 | 52.7 | 49.7 |
