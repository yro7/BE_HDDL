# `train_and_evaluate_on_corruptions` : train propre, train corrompu et contrôles de cible (Pistes 1 et 2)

Ce dossier regroupe l'ensemble des entraînements partageant le même jeu de données, le même tirage de corruptions et la même boucle `run.py` (`--model`) :
- **sur train propre (`p = 0`)** : les baselines des trois méthodes (`mae`, `ijepa`, `lejepa`) et les deux contrôles échangeant uniquement la cible (`mae_latent`, `ijepa_pixels`), qui alimentent le constat initial et la **Piste 2** ;
- **sur train corrompu (`p > 0`)** : la grille d'entraînement bruité ou dégradé, qui alimente la **Piste 1**.

| `--model` | modèle | backbone | grille entraînée | notebook d'analyse détaillée |
|---|---|---|---|---|
| `lejepa` | LeJEPA (SIGReg) | ResNet-18 | complète (74 runs) | [resultats_lejepa.ipynb](resultats_lejepa.ipynb) (propre), [test_corrompu_lejepa.ipynb](test_corrompu_lejepa.ipynb) (corrompu) |
| `ijepa` | I-JEPA, recette officielle | ViT-S/8 | complète (74 runs) | [resultats_ijepa.ipynb](resultats_ijepa.ipynb) |
| `mae` | MAE, recette officielle | ViT-S/8 | complète (74 runs) | [resultats_mae.ipynb](resultats_mae.ipynb) (compare aussi les 3 méthodes) |
| `ijepa_pixels` | contrôle : I-JEPA avec cible en pixels | ViT-S/8 | principale (10 runs) | [resultats_ijepa_pixels.ipynb](resultats_ijepa_pixels.ipynb) |
| `mae_latent` | contrôle : MAE avec cible latente | ViT-S/8 | principale (10 runs) | [resultats_mae_latent.ipynb](resultats_mae_latent.ipynb) (compare les 2 paires) |

- **Grille complète** : baseline propre `p = 0` (2 seeds) + 4 corruptions × sévérités `{1, 3, 5}` × `p ∈ {0,25 ; 0,5 ; 1}` × 2 seeds = **74 runs**.
- **Grille principale** (contrôles) : baseline propre `p = 0` (2 seeds) + 4 corruptions à `p = 1`, sévérité 5 × 2 seeds = **10 runs**.


## Protocole de corruption du train

On reprend les corruptions de Hendrycks & Dietterich (2019, [arXiv:1903.12261](https://arxiv.org/pdf/1903.12261)) via une copie compatible NumPy 2 d'`imagecorruptions` dans `src/ssl_kit/_imagecorruptions/` :
- **4 corruptions d'entraînement** : deux bruits haute fréquence (`gaussian_noise`, `impulse_noise`) et deux dégradations globales basse fréquence (`fog`, `contrast`) ;
- une seule corruption et une seule sévérité par run, appliquées une fois pour toutes au dataset avant la pipeline d'entraînement (augmentations et loss inchangées) ;
- la fraction `p` corrompue est tirée à seed fixe (`DRAW_SEED = 0`, épinglée par test unitaire) : ce sont exactement les mêmes images pour tous les modèles, corruptions, sévérités et seeds d'entraînement, avec tirage emboîté en `p` (les images corrompues à `p = 0,25` le sont aussi à `p = 0,5`).


## Implémentation des 5 modèles

- **LeJEPA (`lejepa`)** : ResNet-18, 200 epochs, batch 256, invariance multi-vues + SIGReg (`λ = 0,02`).
- **I-JEPA (`ijepa`, Assran et al. 2023)** : code officiel Meta dans `src/ssl_kit/_ijepa/` (CC BY-NC 4.0). Encodeur ViT-S/8 à 128 px (grille 16 × 16 identique à ImageNet 224 px / patch 14, échelles de masques officielles conservées), prédicteur 6 blocs, encodeur cible en moyenne mobile EMA (`0,996 → 1`), seule augmentation : recadrage aléatoire `(0,3, 1,0)`, `lr = 1,25e-4` mis à l'échelle du batch. On évalue l'encodeur EMA (moyenne des tokens de patch). Parité vérifiée par `tests/test_ijepa.py`.
- **MAE (`mae`, He et al. 2022)** : code officiel Meta dans `src/ssl_kit/_mae/` (CC BY-NC 4.0). Même ViT-S/8 à 128 px ne voyant que 25 % des patches, décodeur 8 blocs de largeur 512, MSE sur les patches masqués normalisés (`norm_pix_loss=True`), recadrage `(0,2, 1,0)` + retournement horizontal. On évalue la moyenne des tokens de l'encodeur en ligne sur l'image entière non masquée. Parité vérifiée par `tests/test_mae.py`.

**Les deux contrôles (paires minimales de la Piste 2) :**

| | cible en pixels | cible latente |
|---|---|---|
| **recette du MAE** | `mae` | **`mae_latent`** |
| **recette d'I-JEPA** | **`ijepa_pixels`** | `ijepa` |

- **`ijepa_pixels`** (`ijepa.Config(target="pixels")`) : le prédicteur régresse les pixels normalisés patch par patch des blocs cibles (192 sorties au lieu de 384), avec la même loss smooth L1. L'encodeur EMA ne fournit plus la cible mais continue d'être mis à jour et évalué, garantissant des poids initiaux et un protocole identiques à `ijepa`.
- **`mae_latent`** (`mae.Config(target="latent")`) : le décodeur régresse sur les 75 % de patches masqués les tokens `LayerNorm` produits par une copie EMA sans gradient de l'encodeur voyant toute l'image (`0,996 → 1`, 384 sorties au lieu de 192). On évalue l'encodeur en ligne, comme pour `mae`.


## Principaux résultats

### 1. Effet d'un train corrompu (Piste 1)

Points de précision perdus par LeJEPA sur le test propre par rapport à sa baseline (87,4 %, moyenne de 2 seeds) :

| corruption | p = 0,25, sév. 5 | p = 1, sév. 1 | p = 1, sév. 3 | p = 1, sév. 5 |
|---|---|---|---|---|
| `gaussian_noise` | −1,2 | −1,2 | −2,8 | −7,7 |
| `impulse_noise` | −1,2 | −1,3 | −2,5 | −6,8 |
| `fog` | −1,1 | −3,6 | −5,0 | −7,9 |
| `contrast` | −1,6 | −2,5 | −6,4 | −45,1 |

- Sur le test propre, la dégradation reste dans le bruit inter-seeds jusqu'à `p = 0,25`, puis se concentre à `p = 1` (`contrast` sév. 5 à `p = 1` empêche l'apprentissage).
- Sur le test bruité (bruit gaussien sév. 5, `p = 1`), I-JEPA (28 % → 57 %) et LeJEPA (32 % → 76 %) apprennent à ignorer le bruit, tandis que le MAE plafonne à sévérité 5 (17 % → 18 %). En bruit léger (sév. 1), un gain net sur le test bruité est obtenu sans perdre plus de 1 point au propre.

### 2. Effet de la cible vs la recette (Piste 2)

Moyennes sur 2 seeds (rétention = (précision corrompue − 10 %) ÷ (précision propre − 10 %), 10 % étant le hasard sur 10 classes, moyenne des sévérités 1 à 5) :

| métrique | MAE | MAE latent | I-JEPA pixels | I-JEPA |
|---|---|---|---|---|
| précision propre | 64,6 % | 68,2 % | 66,1 % | 70,6 % |
| rétention moyenne (15 corruptions) | 53,9 % | 57,1 % | 68,5 % | 69,0 % |
| rétention, bruits | 38,3 % | 46,6 % | 54,7 % | 67,7 % |
| rétention, flous | 51,0 % | 60,9 % | 77,7 % | 76,1 % |
| rétention, météo | 56,8 % | 46,7 % | 61,8 % | 54,3 % |
| train bruit gaussien (sév. 5) : gain sur ce bruit | +0,7 | +29,0 | +27,3 | +28,7 |
| train bruit impulsionnel (sév. 5) : gain sur ce bruit | +17,8 | +12,4 | +28,0 | +28,6 |

- **Au test (`p = 0`)**, la cible latente protège des corruptions haute fréquence (bruits) et expose aux changements photométriques dans les deux recettes (Spearman avec la fréquence : ρ = +0,66 côté MAE, +0,79 côté I-JEPA ; [figure](results/figures/mae_latent/fig_cible_deux_recettes.png)), tandis que l'écart moyen global entre MAE et I-JEPA vient surtout de la recette (flous : +27 points ; [figure](results/figures/ijepa_pixels/fig6_cible_et_recette_vs_frequence.png)).
- **À l'entraînement (`p = 1`, sév. 5)**, cible et recette interagissent sur le bruit gaussien : changer uniquement la cible (`mae_latent`) ou la recette (`ijepa_pixels`) suffit à débloquer le gain de +27 à +29 points ([figure](results/figures/mae_latent/fig6_deux_paires_minimales.png)).
- **Pas d'effondrement** en `mae_latent` : la sonde en ligne finit à 69,5 % (contre 68,9 % pour `mae`).


## Commandes

```bash
bash scripts/py.sh experiments/train_and_evaluate_on_corruptions/run.py --model mae --p 0                        # baselines propres seules
bash scripts/py.sh experiments/train_and_evaluate_on_corruptions/run.py --model mae --p 1 --severity 5           # figure principale (10 runs)
bash scripts/py.sh experiments/train_and_evaluate_on_corruptions/run.py --model mae                              # grille complète (74 runs)
bash scripts/py.sh experiments/train_and_evaluate_on_corruptions/run.py --model ijepa_pixels mae_latent          # les deux contrôles (10 runs chacun)
bash scripts/py.sh experiments/train_and_evaluate_on_corruptions/spectre_corruptions.py                          # contenu fréquentiel -> results/spectre_corruptions.json
```

Les figures et vérifications de la soutenance sont générées par [oral/oral.ipynb](../../oral/oral.ipynb).

## Fichiers produits

- `results/runs/<model>/<run>.{train.json,log.jsonl,eval.json}` : configuration et commit git, courbes par epoch, métriques d'évaluation ;
- `results/spectre_corruptions.json` : profil fréquentiel des 19 × 5 corruptions du test ;
- `results/figures/<model>/`, `results/tsne/lejepa/` : figures complémentaires générées par les notebooks d'analyse ;
- `$HDDL_RUNS/train_and_evaluate_on_corruptions/<model>/<run>/` : checkpoints et caches de features (hors git).
