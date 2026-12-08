# `color_jitter_and_robustness` : les augmentations de couleur de LeJEPA (Piste 3)

## Question

Entraîné sur images propres ([`train_and_evaluate_on_corruptions`](../train_and_evaluate_on_corruptions)), LeJEPA garde 95 % de sa précision au-dessus du hasard au contraste et 76 % au brouillard (moyenne des sévérités 1 à 5), contre 27 % et 36 % pour I-JEPA. Le poids λ de SIGReg n'explique pas cet écart ([`sigreg_and_robustness`](../sigreg_and_robustness)). Restaient deux candidats : le backbone (ResNet-18 contre ViT-S/8) et les augmentations des vues. LeJEPA applique un ColorJitter (luminosité 0,8, contraste 0,8, saturation 0,8, teinte 0,2) à 80 % de ses vues ; le MAE et I-JEPA n'ont que le recadrage (et le flip pour le MAE). La corruption de contraste est presque une de ces augmentations. Si c'est le ColorJitter qui fait la robustesse, elle doit disparaître sans lui.


## Protocole

La recette LeJEPA de [`train_and_evaluate_on_corruptions`](../train_and_evaluate_on_corruptions) (ResNet-18, Imagenette 128 px, 200 epochs, `λ = 0,02`, 2 seeds), entraînée sur images propres, avec un seul changement : `p_jitter = 0` au lieu de 0,8. Le niveau de gris, le flou, la solarisation, le recadrage et le flip restent identiques, de même que l'évaluation commune (sonde linéaire sur le train propre, test propre puis 19 corruptions × 5 sévérités). La référence avec jitter est `lejepa/p0_s<seed>` de `train_and_evaluate_on_corruptions`.

Les deux runs ont d'abord été faits comme pilote, au commit `deedd40`, avant que `p_jitter` n'existe dans `ssl_kit.pretrain.Config` : le pilote remplaçait `GPUAugment` par la même classe avec `p_jitter=0` pendant l'entraînement seulement. C'est exactement ce que fait désormais `Config(p_jitter=0)`. Leurs fichiers sont repris tels quels ; le chemin de checkpoint inscrit dans les `eval.json` est celui du pilote.


## Résultats

Rétention = (précision corrompue − 10 %) ÷ (précision propre − 10 %) du même modèle, 10 % étant le hasard sur 10 classes, sonde linéaire, moyenne des sévérités 1 à 5 sauf mention. Chaque case : moyenne des 2 seeds (seed 0 · seed 1). Tableau produit par `table.py`.

| rétention (%) | LeJEPA | LeJEPA sans jitter | I-JEPA |
|---|---|---|---|
| précision propre (%) | 87,4 (87,7 · 87,1) | 83,5 (83,6 · 83,5) | 70,6 (70,5 · 70,8) |
| contraste | 94,8 (94,0 · 95,6) | 33,0 (32,6 · 33,4) | 27,3 (26,2 · 28,5) |
| brouillard | 76,1 (74,6 · 77,5) | 41,3 (38,7 · 43,9) | 36,4 (34,0 · 38,9) |
| luminosité | 98,5 (99,0 · 97,9) | 76,3 (76,0 · 76,5) | 71,4 (71,8 · 71,0) |
| givre | 74,5 (73,8 · 75,3) | 41,2 (40,3 · 42,1) | 47,7 (49,0 · 46,5) |
| 3 bruits | 65,0 (63,3 · 66,6) | 56,0 (55,8 · 56,2) | 67,7 (69,2 · 66,2) |
| 15 corruptions | 75,4 (74,7 · 76,0) | 62,5 (61,3 · 63,7) | 69,0 (69,7 · 68,3) |
| contraste, sévérité 5 | 84,0 (81,1 · 87,0) | 4,8 (5,2 · 4,4) | 7,5 (7,2 · 7,7) |
| brouillard, sévérité 5 | 46,2 (43,3 · 49,2) | 19,1 (15,8 · 22,5) | 23,3 (21,8 · 24,8) |

- Sans ColorJitter, LeJEPA perd 62 points de rétention au contraste, 35 au brouillard, 33 au givre et 22 à la luminosité. Les deux seeds s'écartent de 6 points au plus.
- Il retombe près d'I-JEPA sur ces corruptions (à 6 points au plus), et un peu en dessous au brouillard de sévérité 5 ; au contraste de sévérité 5, les deux sont au hasard (5 et 7,5 %). Le ResNet-18 ne protège donc pas à lui seul.
- Le jitter aide aussi un peu ailleurs : sans lui, LeJEPA perd 9 points de rétention sur les bruits et 4 points de précision propre.

**Conclusion.** La robustesse de LeJEPA au contraste et au brouillard vient de son ColorJitter : il apprend à ignorer les changements de couleur et de contraste parce que ses vues en contiennent. Ni le poids de SIGReg ni le backbone ne l'expliquent.

La figure et les chiffres de l'oral (slide 19) sont reproduits par [oral/oral.ipynb](../../oral/oral.ipynb).


## Limites

- 2 seeds, un seul dataset, sonde linéaire seulement.
- On retire tout le ColorJitter d'un coup : on ne sait pas laquelle de ses quatre composantes (luminosité, contraste, saturation, teinte) compte le plus.
- On ne fait pas l'expérience inverse (ajouter le ColorJitter à I-JEPA).


## Relancer

```bash
bash scripts/py.sh experiments/color_jitter_and_robustness/run.py --seed 0 1   # 2 runs (~10 min / run sur L40S)
bash scripts/py.sh experiments/color_jitter_and_robustness/table.py           # le tableau ci-dessus
```
