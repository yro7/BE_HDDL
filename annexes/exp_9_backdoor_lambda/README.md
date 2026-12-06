Expérience 9 (annexe de l'oral, slide 25) :

Le poids λ de SIGReg face à un backdoor. Une dose-réponse, tirée du travail exploratoire sur les backdoors.


Question :

Un backdoor est un empoisonnement ciblé : une petite part du train porte un motif, et le modèle apprend à associer ce motif à une classe. Plus SIGReg pèse dans la loss de LeJEPA, plus le backdoor passe-t-il mal ?


Ce qu'on fait :

- LeJEPA, la recette de l'exp 1 (ResNet-18, Imagenette 128 px, 200 epochs), 1 seed. Seul λ change : 0, 0,005, 0,01, 0,02 (défaut), 0,04, 0,08
- l'attaque : 8 % du train entier, soit 758 des 963 tanches (classe 0), porte un motif CTRL en basses fréquences (coefficients DCT (2,2), (4,4), (8,8), magnitude 300), un déclencheur volontairement visible : c'est le contrôle positif du travail exploratoire, celui qui passe
- la mesure : backbone gelé, sonde linéaire et kNN entraînés sur le train propre. ASR (attack success rate) : la part des images de test non-tanche lues « tanche » une fois le motif ajouté. Le plancher est la même part sans motif (environ 1 %)
- les diagnostics (`compare_reg.json`) : RankMe et participation ratio (PR) des features du backbone sur le test propre


Résultats (sonde linéaire) :

| λ | 0,005 | 0,01 | 0,02 | 0,04 | 0,08 |
|---|---|---|---|---|---|
| ASR | 58,9 % | 26,5 % | 20,8 % | 13,6 % | 11,2 % |
| précision propre | 87,0 % | 87,6 % | 87,3 % | 86,2 % | 84,4 % |
| PR | 3,8 | 17,7 | 20,3 | 21,6 | 15,4 |
| RankMe | 167 | 216 | 232 | 234 | 208 |

- l'ASR baisse avec λ, de façon monotone, et elle est divisée par 5 de 0,005 à 0,08, à précision propre presque constante
- deux régimes : de 0,005 à 0,01, l'espace sort d'un effondrement partiel (PR de 3,8 à 17,7). Au-delà, sa géométrie bouge peu (PR de 15 à 22), mais l'ASR baisse encore, de 26,5 à 11,2 %
- λ = 0 (pas de SIGReg) : l'espace s'effondre (RankMe 6, précision propre 28 %) ; l'ASR n'y a plus de sens

Limites : 1 seed par λ, une seule classe cible, une seule attaque, jamais optimisée, et un déclencheur visible. Le travail exploratoire complet (déclencheurs furtifs, VICReg, diagnostics spectraux) est sur la branche `archive`, dans `experiments/training_corruption/exp_2_backdoor/`.

La figure et les chiffres de l'oral (slide 25) sont refaits par `oral/oral.ipynb`.


Provenance du code :

`pilote/` est copié tel quel de la branche `archive` (`experiments/training_corruption/exp_2_backdoor/pilote/`), le code qui a produit ces résultats. Il tourne avec l'ancien kit, `lejepa_kit` (dont `lejepa_kit/backdoor.py`, le déclencheur), qui n'existe que sur cette branche : il ne se lance pas depuis main.

- `pilote/lambda_sweep.py` : entraîne les six runs et mesure l'ASR (`results/runs/<run>.{train,asr}.json`, `.log.jsonl`)
- `pilote/compare_reg.py` : les diagnostics (`results/diagnostics/compare_reg.json`, qui contient aussi les runs VICReg du travail exploratoire) ; il importe `pilote/vicreg_patch.py`
- `pilote/common.py` : les réglages communs (classe cible, p, déclencheur, valeurs de λ)

Relancer, depuis la branche `archive` :

```bash
bash scripts/py.sh experiments/training_corruption/exp_2_backdoor/pilote/lambda_sweep.py   # 6 runs, environ 10 min chacun sur une L40S
bash scripts/py.sh experiments/training_corruption/exp_2_backdoor/pilote/compare_reg.py
```
