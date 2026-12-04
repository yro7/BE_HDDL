Expérience 5 :

Le contrôle de l'écart MAE / I-JEPA : I-JEPA, mais avec une cible en pixels.


Question :

Entraîné sur du bruit gaussien (p = 1, sévérité 5), I-JEPA devient robuste à ce bruit (57 % sur le test bruité, contre 28 % sans), le MAE non (18 %, contre 17 %).
Mais le MAE et I-JEPA diffèrent par deux choses à la fois : ce qu'ils prédisent (des pixels ou des embeddings) et leur recette (masques, recadrage, décodeur, schedules, encodeur EMA).
Est-ce la cible qui fait l'écart, ou la recette ?


Ce qui change par rapport à l'exp 3 : seulement la cible (`ijepa.Config(target="pixels")`).

- le prédicteur régresse les pixels des blocs masqués, normalisés patch par patch : la cible `norm_pix_loss` du MAE, au lieu des tokens de l'encodeur cible. Même normalisation (une LayerNorm sur chaque patch au lieu de chaque token), même smooth L1
- seule la dernière couche du prédicteur change : 8 x 8 x 3 = 192 sorties au lieu de 384
- l'encodeur EMA ne donne plus la cible, mais il est toujours mis à jour, et c'est toujours lui qu'on évalue, comme dans l'exp 3
- tout le reste est identique : code, masques en blocs, recadrage (échelle 0,3 à 1), optimiseur, schedules, 200 epochs, batch 256, et les mêmes poids initiaux à seed égale

|  | MAE (exp 4) | I-JEPA pixels (exp 5) | I-JEPA (exp 3) |
|---|---|---|---|
| cible | pixels | **pixels** | embeddings de l'encodeur EMA |
| masques | 75 % des patches, au hasard | 4 blocs | 4 blocs |
| décodeur | 8 blocs, largeur 512 | prédicteur 6 blocs, largeur 384 | idem |
| augmentation | recadrage 0,2 à 1, retournement | recadrage 0,3 à 1 | idem |
| encodeur évalué | l'encodeur | l'encodeur EMA | idem |

Lecture :
- si I-JEPA pixels se comporte comme le MAE, c'est la cible qui fait l'écart : l'hypothèse du projet tient
- s'il se comporte comme I-JEPA, c'est la recette, pas la cible
- entre les deux, les deux comptent, et la position entre les deux dit dans quelle proportion

Grille : la baseline et les 4 corruptions à p = 1, sévérité 5, 2 seeds, soit 10 runs, les mêmes que ceux de la figure principale. Chaque modèle est évalué sur le test propre et les 19 x 5 tests corrompus. Les 4 premiers runs (baselines et gaussian_noise) suffisent pour répondre ; les noms des runs sont ceux des exp 3 et 4, pour les apparier.


Vérification (`tests/test_ijepa.py`) : à seed égale, mêmes poids initiaux qu'I-JEPA sauf la dernière couche du prédicteur ; découpage en patches identique à celui du MAE officiel ; cible égale à celle du MAE (à 0,3 % près : variance biaisée au lieu de non biaisée) ; l'encodeur cible n'a plus d'effet sur la loss.
Run de 2 epochs sur une L40S : la loss descend (0,42 puis 0,38), la sonde en ligne monte (21 % puis 24 %).


Relancer :

```bash
bash scripts/py.sh experiments/exp_5_ijepa_pixel_target/run.py                                      # les 10 runs, baselines d'abord
bash scripts/py.sh experiments/exp_5_ijepa_pixel_target/run.py --p 0 1 --corruption gaussian_noise   # les 4 qui suffisent
```

Un run fait environ 55 min sur une L40S (entraînement 45 min, évaluation sur les tests corrompus comprise).


Résultats : à venir.
