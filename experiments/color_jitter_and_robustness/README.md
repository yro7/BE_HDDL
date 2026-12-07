# `color_jitter_and_robustness` : les augmentations de couleur de LeJEPA (Piste 3)

## Question

Entraîné sur images propres ([`train_and_evaluate_on_corruptions`](../train_and_evaluate_on_corruptions)), LeJEPA garde 95 % de sa précision au contraste et 79 % au brouillard (moyenne des sévérités 1 à 5), contre 38 % et 45 % pour I-JEPA. Le poids λ de SIGReg n'explique pas cet écart ([`sigreg_and_robustness`](../sigreg_and_robustness)). Restaient deux candidats : le backbone (ResNet-18 contre ViT-S/8) et les augmentations des vues. LeJEPA applique un ColorJitter (luminosité 0,8, contraste 0,8, saturation 0,8, teinte 0,2) à 80 % de ses vues ; le MAE et I-JEPA n'ont que le recadrage (et le flip pour le MAE). La corruption de contraste est presque une de ces augmentations. Si c'est le ColorJitter qui fait la robustesse, elle doit disparaître sans lui.


## Protocole

La recette LeJEPA de [`train_and_evaluate_on_corruptions`](../train_and_evaluate_on_corruptions) (ResNet-18, Imagenette 128 px, 200 epochs, `λ = 0,02`, 2 seeds), entraînée sur images propres, avec un seul changement : `p_jitter = 0` au lieu de 0,8. Le niveau de gris, le flou, la solarisation, le recadrage et le flip restent identiques, de même que l'évaluation commune (sonde linéaire sur le train propre, test propre puis 19 corruptions × 5 sévérités). La référence avec jitter est `lejepa/p0_s<seed>` de `train_and_evaluate_on_corruptions`.

Les deux runs ont d'abord été faits comme pilote, au commit `deedd40`, avant que `p_jitter` n'existe dans `ssl_kit.pretrain.Config` : le pilote remplaçait `GPUAugment` par la même classe avec `p_jitter=0` pendant l'entraînement seulement. C'est exactement ce que fait désormais `Config(p_jitter=0)`. Leurs fichiers sont repris tels quels ; le chemin de checkpoint inscrit dans les `eval.json` est celui du pilote.


## Résultats

Rétention = précision corrompue ÷ précision propre du même modèle, sonde linéaire, moyenne des sévérités 1 à 5 sauf mention. Chaque case : moyenne des 2 seeds (seed 0 · seed 1). Tableau produit par `table.py`.

| rétention (%) | LeJEPA | LeJEPA sans jitter | I-JEPA |
|---|---|---|---|
| précision propre (%) | 87,4 (87,7 · 87,1) | 83,5 (83,6 · 83,5) | 70,6 (70,5 · 70,8) |
| contraste | 95,4 (94,7 · 96,1) | 41,0 (40,6 · 41,3) | 37,6 (36,6 · 38,6) |
| brouillard | 78,8 (77,5 · 80,1) | 48,3 (46,0 · 50,7) | 45,4 (43,4 · 47,5) |
| luminosité | 98,6 (99,1 · 98,2) | 79,1 (78,8 · 79,4) | 75,5 (75,8 · 75,1) |
| givre | 77,5 (76,8 · 78,1) | 48,2 (47,4 · 49,0) | 55,1 (56,3 · 54,0) |
| 3 bruits | 69,0 (67,5 · 70,5) | 61,3 (61,1 · 61,4) | 72,3 (73,6 · 71,0) |
| 15 corruptions | 78,2 (77,6 · 78,8) | 67,0 (65,9 · 68,0) | 73,4 (74,0 · 72,8) |
| contraste, sévérité 5 | 85,8 (83,2 · 88,5) | 16,2 (16,6 · 15,8) | 20,6 (20,4 · 20,8) |
| brouillard, sévérité 5 | 52,4 (49,8 · 55,0) | 28,8 (25,8 · 31,8) | 34,1 (32,9 · 35,4) |

- Sans ColorJitter, LeJEPA perd 54 points de rétention au contraste, 30 au brouillard, 29 au givre et 20 à la luminosité. Les deux seeds s'écartent de 5 points au plus.
- Il retombe au niveau d'I-JEPA sur ces corruptions, et même un peu en dessous au contraste et au brouillard de sévérité 5. Le ResNet-18 ne protège donc pas à lui seul.
- Le jitter aide aussi un peu ailleurs : sans lui, LeJEPA perd 8 points de rétention sur les bruits et 4 points de précision propre.

**Conclusion.** La robustesse de LeJEPA au contraste et au brouillard vient de son ColorJitter : il apprend à ignorer les changements de couleur et de contraste parce que ses vues en contiennent. Ni le poids de SIGReg ni le backbone ne l'expliquent.

La figure et les chiffres de l'oral (slide 16) sont reproduits par [oral/oral.ipynb](../../oral/oral.ipynb).


## Limites

- 2 seeds, un seul dataset, sonde linéaire seulement.
- On retire tout le ColorJitter d'un coup : on ne sait pas laquelle de ses quatre composantes (luminosité, contraste, saturation, teinte) compte le plus.
- On ne fait pas l'expérience inverse (ajouter le ColorJitter à I-JEPA).


## Relancer

```bash
bash scripts/py.sh experiments/color_jitter_and_robustness/run.py --seed 0 1   # 2 runs (~10 min / run sur L40S)
bash scripts/py.sh experiments/color_jitter_and_robustness/table.py           # le tableau ci-dessus
```
