# `sigreg_and_robustness` : rôle du poids λ de SIGReg dans LeJEPA (Piste 3)

## Question

Entraîné sur images propres ([`train_and_evaluate_on_corruptions`](../train_and_evaluate_on_corruptions)), LeJEPA conserve 84 % de sa précision au-dessus du hasard au contraste de sévérité 5, contre 7 à 8 % pour le MAE et I-JEPA, presque au hasard. LeJEPA se distingue notamment par son régulariseur isotrope SIGReg, pondéré par λ dans la loss. Si c'est SIGReg qui explique cette robustesse aux corruptions globales, la rétention doit varier significativement quand on fait varier λ.


## Protocole

On reprend exactement la recette LeJEPA de [`train_and_evaluate_on_corruptions`](../train_and_evaluate_on_corruptions) (ResNet-18, Imagenette 128 px, 200 epochs, batch 256, 2 seeds) en ne changeant que `λ ∈ {0,005 ; 0,08}`, de part et d'autre de la valeur par défaut `λ = 0,02` déjà entraînée (`lejepa/p0_s<seed>` et `lejepa/gaussian_noise_sev5_p1_s<seed>`).

Deux régimes d'entraînement par valeur de λ :
- train propre (`p = 0`) ;
- train intégralement bruité (`gaussian_noise`, sévérité 5, `p = 1`, mêmes images que [`train_and_evaluate_on_corruptions`](../train_and_evaluate_on_corruptions)).


## Résultats

Sonde linéaire, moyenne de 2 seeds (rétention = (précision corrompue − 10 %) ÷ (précision propre − 10 %), 10 % étant le hasard sur 10 classes, moyenne des sévérités 1 à 5 ; PR = participation ratio des features sur le test propre) :

| λ | train | précision propre | rét. contraste | rét. brouillard | rét. 3 bruits | rét. 15 corruptions | PR |
|---|---|---|---|---|---|---|---|
| 0,005 | propre | 87,5 % | 93,3 % | 79,1 % | 68,6 % | 76,5 % | 7,8 |
| 0,02 (défaut) | propre | 87,4 % | 94,8 % | 76,1 % | 65,0 % | 75,4 % | 20,1 |
| 0,08 | propre | 84,5 % | 94,0 % | 73,0 % | 61,7 % | 74,7 % | 16,6 |
| 0,005 | bruit gaussien | 80,4 % | 81,2 % | 73,7 % | 98,8 % | 88,8 % | 10,4 |
| 0,02 (défaut) | bruit gaussien | 79,7 % | 85,6 % | 66,5 % | 98,5 % | 88,7 % | 16,7 |
| 0,08 | bruit gaussien | 75,7 % | 82,4 % | 61,2 % | 96,8 % | 86,3 % | 15,5 |

- **λ modifie bien la géométrie latente** : sur le train propre, le participation ratio vaut 7,8 directions effectives à `λ = 0,005` (3,4 et 12,1 selon la seed), puis 15 à 21 au-dessus (20,1 en moyenne à 0,02, 16,6 à 0,08).
- **Le contraste ne bouge pas ; le brouillard et le bruit baissent un peu quand λ augmente.** Au contraste, les trois λ conservent 93 à 95 % de rétention moyenne. De `λ = 0,005` à `0,08`, la rétention au brouillard passe de 79,1 à 73,0 % et celle aux trois bruits de 68,6 à 61,7 % : la baisse se retrouve dans les deux seeds (brouillard −4,6 et −7,7 points, bruits −4,2 et −9,7), alors que deux seeds d'un même λ s'écartent d'au plus 4,6 points sur ces rétentions moyennes. Elle reste modeste : 1,8 point sur la moyenne des 15 corruptions (76,5 → 74,7 %), contre 34,8 points au brouillard pour le `ColorJitter`, et elle n'est pas monotone (en seed 0, elle se fait entièrement entre 0,005 et 0,02). Comparées sévérité par sévérité, les rétentions sont plus bruitées : jusqu'à 9,7 points d'écart entre les λ, mais aussi jusqu'à 13,0 points entre deux seeds d'un même λ.
- Un λ élevé coûte légèrement en précision propre (−3 points à `λ = 0,08`) sans gain de rétention.

**Conclusion.** Dans la plage stable sans effondrement, le poids λ de SIGReg n'explique pas la résistance de LeJEPA au contraste et au brouillard, qui provient de son `ColorJitter` ([`color_jitter_and_robustness`](../color_jitter_and_robustness)) ; un λ élevé dégrade même légèrement le brouillard et le bruit.

La figure et les chiffres de l'oral (slide 18) sont reproduits par [oral/oral.ipynb](../../oral/oral.ipynb).


## Relancer

```bash
bash scripts/py.sh experiments/sigreg_and_robustness/run.py --seed 0 1   # 8 runs (~22 min / run sur L40S)
```
