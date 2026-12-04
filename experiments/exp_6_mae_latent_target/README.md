Expérience 6 :

Le miroir de l'exp 5 : le MAE, mais avec une cible latente.


Question :

L'exp 5 garde la recette d'I-JEPA et remplace sa cible par des pixels. Ici, on garde la recette du MAE et on remplace sa cible par celle d'I-JEPA.
Si les deux échanges déplacent la robustesse dans le même sens, l'effet de la cible ne dépend pas de la recette : c'est la deuxième paire minimale.


Ce qui change par rapport à l'exp 4 : seulement la cible (`mae.Config(target="latent")`).

- le décodeur régresse, sur les patches masqués, les tokens d'une copie EMA de l'encodeur qui voit toute l'image, après une LayerNorm : la cible d'I-JEPA, au lieu des pixels normalisés
- la copie EMA suit le schedule d'I-JEPA (momentum de 0,996 à 1) ; elle ne sert qu'à donner la cible
- seule la dernière couche du décodeur change : 384 sorties (la largeur de l'encodeur) au lieu de 8 x 8 x 3 = 192
- tout le reste est celui du MAE : masquage aléatoire de 75 %, décodeur 8 blocs de largeur 512, recadrage (échelle 0,2 à 1) et retournement, optimiseur, schedules, erreur quadratique sur les patches masqués, 200 epochs, batch 256, et les mêmes poids initiaux à seed égale. On évalue l'encodeur en ligne, comme pour le MAE

|  | MAE (exp 4) | MAE latent (exp 6) | I-JEPA pixels (exp 5) | I-JEPA (exp 3) |
|---|---|---|---|---|
| cible | pixels | **embeddings de l'encodeur EMA** | **pixels** | embeddings de l'encodeur EMA |
| recette | MAE | MAE | I-JEPA | I-JEPA |

Lecture : la cible est comparée à recette fixée deux fois, MAE contre MAE latent et I-JEPA pixels contre I-JEPA.
- si les deux écarts vont dans le même sens, par famille de corruptions, l'effet de la cible tient quelle que soit la recette
- si seul l'un des deux bouge, l'effet de la cible dépend de la recette

Risque propre à cette direction : avec une cible latente, le modèle peut s'effondrer (tout envoyer sur une même représentation), ce que l'exp 5 ne pouvait pas faire. La sonde en ligne, toutes les 10 epochs, le montrerait.

Grille : celle de l'exp 5, la baseline et les 4 corruptions à p = 1, sévérité 5, 2 seeds, soit 10 runs. Les 2 baselines suffisent pour la robustesse au test ; les noms des runs sont ceux des exp 3 à 5, pour les apparier.


Vérification (`tests/test_mae.py`) : à seed égale, mêmes poids initiaux que le MAE sauf la dernière couche du décodeur, et la copie EMA part de l'encodeur ; la cible est l'encodeur officiel sur l'image entière, après LayerNorm, et la loss l'erreur quadratique officielle sur les patches masqués ; les gradients ne touchent pas la copie EMA ; la mise à jour est bien une moyenne exponentielle ; les checkpoints de l'exp 4 se chargent toujours comme des MAE.
Run de 2 epochs courtes (batch 64, 1024 images) sur une L40S : la boucle tourne, la loss descend.


Relancer :

```bash
bash scripts/py.sh experiments/exp_6_mae_latent_target/run.py         # les 10 runs, baselines d'abord
bash scripts/py.sh experiments/exp_6_mae_latent_target/run.py --p 0   # les 2 baselines
```


Résultats : à venir.
