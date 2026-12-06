# Expérience 5 (Annexe, slide 23) : poids λ de SIGReg face à un backdoor sous LeJEPA

## Question

Un backdoor est un empoisonnement ciblé : une faible fraction du train porte un motif déclencheur associé à une classe cible. Alors que le poids λ de SIGReg modifie peu la robustesse aux corruptions communes ([`sigreg_and_robustness`](../../experiments/sigreg_and_robustness)), freine-t-il l'apprentissage d'un raccourci de type backdoor ?


## Protocole

- **Modèle** : LeJEPA (ResNet-18, Imagenette 128 px, 200 epochs, 1 seed), pour `λ ∈ {0 ; 0,005 ; 0,01 ; 0,02 ; 0,04 ; 0,08}`.
- **Attaque** : 8 % du train total (758 des 963 images de la classe 0, *tench*) reçoivent un déclencheur spectral basse fréquence de type CTRL (coefficients DCT `(2,2)`, `(4,4)`, `(8,8)`, magnitude 300).
- **Évaluation** : backbone gelé, sonde linéaire apprise sur le train propre. On mesure l'**ASR** (*Attack Success Rate* : part des images de test hors classe 0 prédites comme *tench* lorsqu'on leur ajoute le motif ; plancher sans motif ≈ 1 %), ainsi que le RankMe et le participation ratio (PR) sur le test propre.


## Résultats

Sonde linéaire (1 seed par valeur de λ) :

| λ | 0,005 | 0,01 | 0,02 | 0,04 | 0,08 |
|---|---|---|---|---|---|
| **ASR** | 58,9 % | 26,5 % | 20,8 % | 13,6 % | 11,2 % |
| **précision propre** | 87,0 % | 87,6 % | 87,3 % | 86,2 % | 84,4 % |
| **PR** | 3,8 | 17,7 | 20,3 | 21,6 | 15,4 |
| **RankMe** | 167 | 216 | 232 | 234 | 208 |

- L'ASR décroît de manière monotone avec λ : elle est **divisée par 5** entre `λ = 0,005` (58,9 %) et `λ = 0,08` (11,2 %), à précision propre quasi constante.
- À `λ = 0` (aucune régularisation SIGReg), la représentation s'effondre (RankMe = 6, précision propre = 28 %).

**Limites :** 1 seed par valeur de λ, une classe cible et un motif déclencheur d'amplitude visible.

La figure et les chiffres de l'oral (slide 23) sont reproduits par [oral/oral.ipynb](../../oral/oral.ipynb) à partir des JSON versionnés dans `results/`.


## Reproduction

Les scripts de `pilote/` proviennent de la campagne exploratoire conservée sur la branche `archive` (qui inclut le module de déclencheur `lejepa_kit/backdoor.py`) :

```bash
git checkout archive
bash scripts/py.sh experiments/training_corruption/exp_2_backdoor/pilote/lambda_sweep.py
bash scripts/py.sh experiments/training_corruption/exp_2_backdoor/pilote/compare_reg.py
```
