Expérience 2 :

Le poids λ de SIGReg dans LeJEPA. Est-ce lui qui rend LeJEPA robuste au contraste et au brouillard ?


Question :

Entraîné sur images propres, LeJEPA garde 86 % de sa précision au contraste de sévérité 5, contre 21 à 22 % pour le MAE et I-JEPA (exp 1). LeJEPA se distingue par SIGReg, qui régularise l'espace latent. Si c'est SIGReg qui fait la robustesse, elle doit bouger quand on change son poids λ.


Ce qu'on fait : la recette de l'exp 1 (LeJEPA, ResNet-18, Imagenette 128 px, 200 epochs, 2 seeds), seul λ change : 0,005 et 0,08, de part et d'autre du défaut 0,02, que l'exp 1 a déjà entraîné (`lejepa/p0_s<seed>`). Deux trains pour chaque λ : le train propre, et le train entièrement corrompu par le bruit gaussien de sévérité 5 (p = 1, mêmes images que l'exp 1). Puis l'évaluation commune, test corrompu compris.


Résultats (sonde linéaire, moyenne de 2 seeds ; rétention = précision corrompue ÷ précision propre, moyenne des sévérités 1 à 5 ; PR : participation ratio des features sur le test propre) :

| λ | train | précision propre | contraste | brouillard | 3 bruits | 15 corruptions | PR |
|---|---|---|---|---|---|---|---|
| 0,005 | propre | 87,5 % | 94,0 % | 81,5 % | 72,2 % | 79,2 % | 7,8 |
| 0,02 (exp 1) | propre | 87,4 % | 95,4 % | 78,8 % | 69,0 % | 78,2 % | 20,1 |
| 0,08 | propre | 84,5 % | 94,7 % | 76,2 % | 66,2 % | 77,7 % | 16,6 |
| 0,005 | bruit gaussien | 80,4 % | 83,6 % | 77,0 % | 99,0 % | 90,2 % | 10,4 |
| 0,02 (exp 1) | bruit gaussien | 79,7 % | 87,4 % | 70,7 % | 98,7 % | 90,2 % | 16,7 |
| 0,08 | bruit gaussien | 75,7 % | 84,7 % | 66,3 % | 97,2 % | 88,1 % | 15,5 |

- λ change la géométrie de l'espace latent : de 8 à 20 directions effectives (PR) sur le train propre
- la rétention, elle, bouge peu : 8 points au plus entre les trois λ, à une sévérité donnée, contre 7 entre les deux seeds d'un même λ. Sur le contraste, les trois λ gardent 94 à 95 % de leur précision
- un λ plus fort coûte un peu de précision propre (−3 points à λ = 0,08) et ne protège pas mieux

Conclusion : dans cette plage, le poids de SIGReg n'explique pas la robustesse de LeJEPA au contraste et au brouillard. Restent le backbone (ResNet-18 contre ViT-S/8) et les augmentations de couleur, non isolés.

Limites : deux valeurs de λ, 2 seeds ; λ = 0 n'est pas entraîné ici (sans SIGReg, l'espace s'effondre : voir `annexes/exp_5_backdoor_lambda`, le seul run à λ = 0).

La figure et les chiffres de l'oral (slide 15) sont refaits par `oral/oral.ipynb`.


Relancer :

```bash
bash scripts/py.sh experiments/exp_2_lejepa_lambda/run.py --seed 0 1   # 8 runs, environ 22 min chacun sur une L40S
```

Les runs ont d'abord été lancés comme un pilote, avec ce code, au commit `fdc0cca` de main (écrit dans chaque `train.json`), puis rangés ici.
