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


Résultats ([resultats.ipynb](resultats.ipynb), 10 runs sur 10, moyennes de 2 seeds) :

|  | MAE (exp 4) | I-JEPA pixels (exp 5) | I-JEPA (exp 3) |
|---|---|---|---|
| précision propre | 64,6 % | 66,1 % | 70,6 % |
| rétention, 15 corruptions | 61,1 % | 73,2 % | 73,4 % |
| rétention, bruit | 47,9 % | 61,5 % | 72,3 % |
| rétention, flou | 58,6 % | 81,1 % | 79,5 % |
| rétention, météo | 63,5 % | 67,6 % | 60,8 % |
| entraîné sur bruit gaussien : gain sur ce bruit (sév. 5) | +0,7 | +27,3 | +28,7 |
| entraîné sur bruit impulsionnel : gain sur ce bruit (sév. 5) | +17,8 | +28,0 | +28,6 |

- en moyenne, I-JEPA pixels retient autant qu'I-JEPA : l'écart moyen avec le MAE vient de la recette, pas de la cible
- la cible change le profil : la cible latente gagne 11 points de rétention sur les bruits et en perd 4 à 12 sur les corruptions photométriques. Son effet croît avec la fréquence de la corruption (Spearman ρ = +0,83, p = 1e-5) ; celui de la recette non (ρ = +0,34, p = 0,2), qui fait surtout l'écart sur les flous (+22 points) ([figure](results/figures/fig6_cible_et_recette_vs_frequence.png))
- entraîné sur du bruit, I-JEPA pixels apprend à l'ignorer presque autant qu'I-JEPA : dans la recette d'I-JEPA, une cible en pixels n'empêche pas d'apprendre l'invariance au bruit ([figure](results/figures/fig5_cible_pixels_ou_embeddings.png))
- la cible compte pour la précision propre et surtout pour le kNN (56,8 % contre 66,8 %)

Réponse : ni la cible seule, ni la recette seule. La recette porte l'écart moyen et l'apprentissage de l'invariance au bruit ; la cible déplace la robustesse selon la fréquence. L'exp 6 fait le contrôle miroir dans la recette du MAE.
