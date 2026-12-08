# `exp_4_pretrained_vith` : vérification externe sur MAE et I-JEPA ViT-H/14 publics (Piste 2, annexe)

## Question

Nos entraînements from scratch sont menés à échelle modeste (ViT-S/8, Imagenette 128 px). L'écart de robustesse au bruit observé entre le MAE et I-JEPA se maintient-il sur de grands modèles publics pré-entraînés sur ImageNet-1k ?


## Protocole (sans réentraînement)

Deux checkpoints officiels ViT-H/14 pré-entraînés sur ImageNet-1k (224 px) sont passés exactement dans la même évaluation (`ssl_kit.evaluate`) : backbone gelé, sonde linéaire et kNN appris sur le train propre d'Imagenette, puis test propre et 19 × 5 tests corrompus.

- **MAE** : `vit_huge_patch14_224.mae` via `timm` (1 600 epochs).
- **I-JEPA** : checkpoint officiel Meta `IN1K-vit.h.14-300e` (300 epochs), chargé depuis son `target_encoder` (l'encodeur EMA évalué par l'article).
- **Extraction** : moyenne des tokens de patch (`models.Adapter`), comme pour nos ViT-S/8.

Il s'agit d'un test de **validité externe** et non d'une paire minimale (masquage, durée d'entraînement et recettes diffèrent).


## Résultats

Rétention = (précision corrompue − 10 %) ÷ (précision propre − 10 %), 10 % étant le hasard sur 10 classes, moyenne des sévérités 1 à 5 :

| métrique | MAE ViT-S | I-JEPA ViT-S | MAE ViT-H | I-JEPA ViT-H |
|---|---|---|---|---|
| précision propre (sonde linéaire) | 64,6 % | 70,6 % | 94,0 % | 98,3 % |
| kNN propre | 55,9 % | 66,8 % | 59,8 % | 97,1 % |
| rétention moyenne (15 corruptions) | 53,9 % | 69,0 % | 59,7 % | 81,1 % |
| rétention, bruits | 38,3 % | 67,7 % | 43,2 % | 65,0 % |
| rétention, flous | 51,0 % | 76,1 % | 51,3 % | 77,1 % |
| rétention, météo | 56,8 % | 54,3 % | 78,3 % | 92,1 % |
| rétention, numérique | 65,7 % | 77,5 % | 62,0 % | 86,1 % |

- **Ce qui se confirme à grande échelle** : sous bruit, le MAE conserve 38 % (ViT-S) et 43 % (ViT-H) de sa précision au-dessus du hasard, contre 65 à 68 % pour I-JEPA (même constat sur les flous). Passer de 64,6 % à 94,0 % de précision propre ne gomme pas la vulnérabilité du MAE gelé aux hautes fréquences. L'écart I-JEPA − MAE corruption par corruption reste fortement corrélé entre ViT-S et ViT-H (Spearman `ρ = +0,66`, `p = 0,002`) et croît avec la fréquence (`ρ = +0,53`).
- **Ce qui diffère** : en ViT-H, I-JEPA surpasse également le MAE sur les corruptions photométriques (+8 à +20 points).

**Limites :** une seule paire publique non minimale ; redimensionnement `160 px → 224 px` atténuant légèrement les hautes fréquences ; kNN bas du MAE ViT-H (59,8 %), conforme au fait connu que les features brutes du MAE sont prévues pour le fine-tuning.

La figure et les chiffres de l'oral (slide 25) sont reproduits par [oral/oral.ipynb](../../oral/oral.ipynb).


## Relancer

```bash
bash scripts/py.sh annexes/exp_4_pretrained_vith/run.py            # évalue les 2 checkpoints (~50 min / modèle sur L40S)
bash scripts/py.sh annexes/exp_4_pretrained_vith/run.py --reeval   # recalcule l'évaluation depuis le cache
```
