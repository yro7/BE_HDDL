# `sigreg_and_robustness` : rôle du poids λ de SIGReg dans LeJEPA (Piste 3)

## Question

Entraîné sur images propres ([`train_and_evaluate_on_corruptions`](../train_and_evaluate_on_corruptions)), LeJEPA conserve 86 % de sa précision au contraste de sévérité 5, contre 21 à 22 % pour le MAE et I-JEPA. LeJEPA se distingue notamment par son régulariseur isotrope SIGReg, pondéré par λ dans la loss. Si c'est SIGReg qui explique cette robustesse aux corruptions globales, la rétention doit varier significativement quand on fait varier λ.


## Protocole

On reprend exactement la recette LeJEPA de [`train_and_evaluate_on_corruptions`](../train_and_evaluate_on_corruptions) (ResNet-18, Imagenette 128 px, 200 epochs, batch 256, 2 seeds) en ne changeant que `λ ∈ {0,005 ; 0,08}`, de part et d'autre de la valeur par défaut `λ = 0,02` déjà entraînée (`lejepa/p0_s<seed>` et `lejepa/gaussian_noise_sev5_p1_s<seed>`).

Deux régimes d'entraînement par valeur de λ :
- train propre (`p = 0`) ;
- train intégralement bruité (`gaussian_noise`, sévérité 5, `p = 1`, mêmes images que [`train_and_evaluate_on_corruptions`](../train_and_evaluate_on_corruptions)).


## Résultats

Sonde linéaire, moyenne de 2 seeds (rétention = précision corrompue ÷ précision propre, moyenne des sévérités 1 à 5 ; PR = participation ratio des features sur le test propre) :

| λ | train | précision propre | rét. contraste | rét. brouillard | rét. 3 bruits | rét. 15 corruptions | PR |
|---|---|---|---|---|---|---|---|
| 0,005 | propre | 87,5 % | 94,0 % | 81,5 % | 72,2 % | 79,2 % | 7,8 |
| 0,02 (défaut) | propre | 87,4 % | 95,4 % | 78,8 % | 69,0 % | 78,2 % | 20,1 |
| 0,08 | propre | 84,5 % | 94,7 % | 76,2 % | 66,2 % | 77,7 % | 16,6 |
| 0,005 | bruit gaussien | 80,4 % | 83,6 % | 77,0 % | 99,0 % | 90,2 % | 10,4 |
| 0,02 (défaut) | bruit gaussien | 79,7 % | 87,4 % | 70,7 % | 98,7 % | 90,2 % | 16,7 |
| 0,08 | bruit gaussien | 75,7 % | 84,7 % | 66,3 % | 97,2 % | 88,1 % | 15,5 |

- **λ modifie bien la géométrie latente** : le participation ratio passe de 7,8 à 20,1 directions effectives sur le train propre.
- **La robustesse aux corruptions communes bouge très peu** : 8 points d'écart maximal entre les trois λ à sévérité fixée, contre jusqu'à 7 points entre deux seeds d'un même λ. Sur le contraste, les trois valeurs de λ conservent 94 à 95 % de rétention moyenne.
- Un λ élevé coûte légèrement en précision propre (−3 points à `λ = 0,08`) sans gain de rétention.

**Conclusion.** Dans la plage stable sans effondrement, le poids λ de SIGReg n'explique pas la résistance de LeJEPA au contraste et au brouillard ; celle-ci provient de son `ColorJitter` ([`color_jitter_and_robustness`](../color_jitter_and_robustness)), tandis que λ protège efficacement contre un empoisonnement par backdoor ([`exp_5_backdoor_lambda`](../../annexes/exp_5_backdoor_lambda)).

La figure et les chiffres de l'oral (slide 15) sont reproduits par [oral/oral.ipynb](../../oral/oral.ipynb).


## Relancer

```bash
bash scripts/py.sh experiments/sigreg_and_robustness/run.py --seed 0 1   # 8 runs (~22 min / run sur L40S)
```
