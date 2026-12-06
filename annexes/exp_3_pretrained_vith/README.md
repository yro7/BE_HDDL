Expérience 3 (annexe de l'oral, slide 23) :

Une vérification externe : les MAE et I-JEPA publics en ViT-H, passés dans notre évaluation.


Question :

Nos modèles sont petits (ViT-S, Imagenette, 65 à 70 % de précision propre). Les écarts de robustesse au test entre le MAE et I-JEPA tiennent-ils sur de grands modèles publics ?


Ce qu'on fait : rien n'est entraîné. Les deux checkpoints publics ViT-H/14, pré-entraînés sur ImageNet-1k, sont évalués exactement comme les nôtres : backbone gelé, sonde linéaire et kNN sur le train propre d'Imagenette, test propre et 19 x 5 tests corrompus.

- MAE : `vit_huge_patch14_224.mae` de timm (1600 epochs)
- I-JEPA : le checkpoint officiel `IN1K-vit.h.14-300e` (300 epochs), lu depuis son `target_encoder`, l'encodeur EMA que l'article évalue (timm chargerait l'encodeur de contexte)
- lecture des features : moyenne des tokens de patch (`models.Adapter`), comme pour nos modèles

Ce n'est pas une paire minimale : masquage, nombre d'epochs et recette diffèrent. On vérifie la validité externe, pas une cause.


Résultats (rétention = précision corrompue ÷ précision propre, moyenne des 5 sévérités) :

|  | MAE ViT-S (exp 1) | I-JEPA ViT-S (exp 1) | MAE ViT-H | I-JEPA ViT-H |
|---|---|---|---|---|
| précision propre | 64,6 % | 70,6 % | 94,0 % | 98,3 % |
| kNN propre | 55,9 % | 66,8 % | 59,8 % | 97,1 % |
| rétention, 15 corruptions | 61,1 % | 73,4 % | 64,0 % | 83,0 % |
| bruit | 47,9 % | 72,3 % | 49,2 % | 68,5 % |
| flou | 58,6 % | 79,5 % | 56,4 % | 79,4 % |
| météo | 63,5 % | 60,8 % | 80,6 % | 92,9 % |
| numérique | 71,0 % | 80,6 % | 66,0 % | 87,5 % |

- ce qui se retrouve : le MAE garde environ 49 % de sa précision sous bruit aux deux échelles, I-JEPA environ 70 %. Sur le flou aussi. La précision propre passe de 65 à 94 % sans changer la rétention du MAE au bruit : sa fragilité n'est pas un artefact de notre échelle
- corruption par corruption, l'écart I-JEPA − MAE en ViT-H ressemble à celui en ViT-S (Spearman ρ = +0,66, p = 0,002, 19 corruptions) et croît avec la fréquence (ρ = +0,53, p = 0,02, contre +0,78 en ViT-S)
- ce qui ne se retrouve pas : en ViT-S, le MAE retient mieux qu'I-JEPA sur les corruptions photométriques (contraste, fog, luminosité, givre, saturation : −1 à −11 points). En ViT-H, I-JEPA gagne aussi sur celles-là (+7 à +18 points)


Limites : une paire de modèles, un checkpoint chacun ; pas une paire minimale ; le test corrompu est stocké en 160 px puis agrandi en 224 px, ce qui adoucit un peu le bruit ; le kNN du MAE ViT-H est très bas (60 %), ses features sont peu utilisables telles quelles, ce que décrit aussi la littérature.

La figure et les chiffres de l'oral (slide 23, en annexe) sont refaits par `oral/oral.ipynb`.


Relancer :

```bash
bash scripts/py.sh annexes/exp_3_pretrained_vith/run.py            # les 2 modèles, environ 50 min chacun sur une L40S
bash scripts/py.sh annexes/exp_3_pretrained_vith/run.py --reeval   # refaire les évaluations
```

Les deux évaluations ont d'abord été lancées comme un pilote, avec le même code (`models.Adapter`, `evaluate`), puis rangées ici.
