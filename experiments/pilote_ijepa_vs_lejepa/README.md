Pilote : I-JEPA est-il plus sensible au bruit que LeJEPA, à conditions égales ?

Statut : pilote exploratoire, non commité. Les runs I-JEPA sont ceux de Mehdi (branche `origin/ijepa`, lue avec `git show`, jamais modifiée).


Idée :

Mettre LeJEPA dans les conditions des runs I-JEPA de Mehdi, pour que la comparaison ne change qu'une chose : l'objectif d'entraînement.
Deux lectures de « sensible au bruit » :
- (a) entraîné sur un train 100 % bruité, combien le modèle perd-il sur le test propre ?
- (b) entraîné sur du propre, combien perd-il sur le test bruité ? Et combien le train bruité en rend-il ?


Conditions :

| | I-JEPA (Mehdi) | LeJEPA (ce pilote) |
|---|---|---|
| données | CIFAR-10, 32 px | idem |
| backbone | ViT-S, patch 2 (256 tokens) | ViT-S, **patch 4 (64 tokens)** |
| epochs | 100 (et 300) | 100 |
| objectif | masquage multi-blocs, EMA, prédicteur | V = 4 vues, SIGReg λ = 0,02 |
| augmentations | recadrage seul (0,3 à 1) | GPUAugment du kit (recadrage, couleur, gris, flou, solarisation, flip) |
| optimisation | AdamW, lr 2,5e-4, wd 0,04 → 0,4, bs 512 | AdamW, lr 5e-4, wd 0,05, bs 256 (ViT-S du pilote exp_0) |
| train bruité | bruit gaussien σ = 0,10 (CIFAR-10-C, sévérité 5), p = 1, figé, graine (0, i) par image | même formule, même σ, même graine (*) |
| test corrompu | CIFAR-10-C officiel, 19 corruptions × 5 sévérités | idem (même archive, md5 vérifié) |
| sonde | standardisation + linéaire, AdamW 1e-3, wd 1e-4, 100 epochs, train propre | sonde du kit (LayerNorm + linéaire, wd 1e-6) **et** celle de Mehdi, recopiée |
| features | moyenne des tokens de patch (encodeur cible) | sortie du backbone (token CLS) |
| seeds | 1 à 100 epochs ; 3 (propre) et 1 (bruité) à 300 epochs | 2 (0 et 1) |

(*) notre train CIFAR-10 n'est pas stocké dans l'ordre de torchvision : l'image i reçoit un autre tirage que chez Mehdi, de même loi. Écart moyen au propre : 19,49 niveaux de gris, contre 19,51 pour gaussian_noise s5 de CIFAR-10-C.

Pourquoi patch 4 et pas 2 : en patch 2, 4 vues × 256 images ne tiennent pas dans les 37 Go libres. Avec le gradient checkpointing, il faut 2,1 min par epoch, soit 3,5 h par run et 14 h pour la grille. En patch 4, c'est 0,5 min par epoch, 51 min par run. On a gardé le nombre d'epochs : chez I-JEPA, il change complètement le profil au bruit (voir plus bas).

Lancer :

  setsid nohup bash scripts/py.sh experiments/pilote_ijepa_vs_lejepa/run.py > /scratch/hddl/pilote_ijepa.log 2>&1 < /dev/null &
  bash scripts/py.sh experiments/pilote_ijepa_vs_lejepa/analyse.py [--probe linear_mehdi]

Fichiers :
- `common.py` : train bruité, CIFAR-10-C, sonde de Mehdi, évaluation
- `run.py` : la grille (p ∈ {0, 1} × 2 seeds), checkpoints aux epochs 5, 10, 25, 50 et 100
- `analyse.py` : les tableaux ci-dessous
- `bench.py` : la mesure de débit patch 2 / patch 4
- `eval_exp0.py` : contrôle de durée, le LeJEPA ViT-S/4 à 200 epochs du pilote exp_0 (même recette, 1 seed), évalué pareil
- `results/runs/` : entraînement ; `results/c10c/` : évaluations. Checkpoints dans `$HDDL_RUNS/pilote_ijepa_vs_lejepa/`

Coût : 4 runs de 51 min plus 21 évaluations d'environ 1 min, soit ~3,9 h de GPU (L40S), le 2 décembre.


Résultats (sonde linéaire, train propre ; en %) :

| modèle | seeds | propre | bruit gaussien s1 → s5 | moy. 15 corr. | moy. 3 bruits | moy. 12 autres |
|---|---|---|---|---|---|---|
| I-JEPA 100 ep, propre | 1 | 59,3 | 53,9 / 49,0 / 43,2 / 39,3 / 37,3 | 49,8 | 44,0 | 51,3 |
| I-JEPA 100 ep, bruité | 1 | 54,9 | 54,2 / 52,5 / 50,2 / 47,5 / 45,6 | 47,4 | 48,4 | 47,2 |
| I-JEPA 300 ep, propre | 3 | 70,9 ± 0,8 | 38,9 / 27,1 / 20,2 / 18,5 / 17,1 | 55,9 | 34,3 ± 3,8 | 61,3 |
| I-JEPA 300 ep, bruité | 1 | 65,6 | 64,2 / 60,7 / 56,0 / 52,7 / 49,7 | 55,8 | 57,1 | 55,5 |
| LeJEPA 100 ep, propre | 2 | 87,5 ± 0,3 | 78,2 / 66,2 / 52,2 / 45,0 / 39,4 | 75,9 | 60,3 ± 0,9 | 79,8 |
| LeJEPA 100 ep, bruité | 2 | 77,6 ± 0,5 | 74,9 / 71,9 / 69,0 / 67,5 / 65,8 | 69,3 | 68,4 ± 0,2 | 69,5 |
| LeJEPA 200 ep, propre (exp_0) | 1 | 91,2 | 84,0 / 73,2 / 60,4 / 53,5 / 46,8 | 80,8 | 66,1 | 84,5 |

Avec la sonde de Mehdi au lieu de celle du kit, LeJEPA bouge de 0,3 pt au plus (87,6 propre, 39,6 à s5) : la recette de sonde n'explique rien.

(a) Train 100 % bruité, coût sur le test propre :

| | propre | bruité | perte | perte relative |
|---|---|---|---|---|
| I-JEPA 100 ep | 59,3 | 54,9 | −4,4 pts | −7,3 % |
| I-JEPA 300 ep | 70,9 | 65,6 | −5,3 pts | −7,4 % |
| LeJEPA 100 ep | 87,5 | 77,6 | −9,8 pts | −11,2 % |

(b) Bruit gaussien au test, modèle propre :

| | chute s1 | chute s5 | s5 / propre | gain du train bruité à s5 |
|---|---|---|---|---|
| I-JEPA 100 ep | −5,4 pts | −22,0 pts | 0,63 | +8,3 pts |
| I-JEPA 300 ep | −32,0 pts | −53,8 pts | 0,24 | +32,6 pts |
| LeJEPA 100 ep | −9,3 pts | −48,0 pts | 0,45 | +26,4 pts |
| LeJEPA 200 ep | −7,2 pts | −44,4 pts | 0,51 | – |

Les deux modèles n'ont pas la même accuracy propre (59 à 71 contre 87), donc les chutes brutes ne se comparent pas directement.
Robustesse effective (Taori et al. 2020) : droite logit-logit de l'accuracy corrompue contre l'accuracy propre, ajustée sur les 10 checkpoints des LeJEPA propres (epochs 5 à 100, propre de 56 à 88, ce qui couvre I-JEPA sans extrapoler). Écart à la droite, en points :

| modèle | propre | 15 corr. | 3 bruits | 12 autres |
|---|---|---|---|---|
| I-JEPA 100 ep, propre | 59,3 | −0,8 | −2,3 | −0,4 |
| I-JEPA 100 ep, bruité | 54,9 | −0,1 | +3,5 | −0,9 |
| I-JEPA 300 ep, propre | 70,9 | −3,7 ± 1,0 | **−16,0 ± 4,0** | −0,8 ± 0,4 |
| I-JEPA 300 ep, bruité | 65,6 | +0,4 | +8,7 | −1,7 |
| LeJEPA 100 ep, propre | 87,5 | +0,4 | +1,8 | +0,2 |
| LeJEPA 100 ep, bruité | 77,6 | +3,8 | +15,3 | +0,8 |
| LeJEPA 200 ep, propre | 91,2 | +0,5 | +4,6 | +0,1 |

Dispersion des checkpoints autour de la droite : 0,4 pt (15 corr.) et 2,0 pts (bruits). Sur le bruit, LeJEPA n'est pas monotone pendant l'entraînement : gaussien s5 à 38 % aux epochs 5 et 10, 30 % à 25, 34 % à 50, 39-40 % à 100, 47 % à 200.


Verdict :

« I-JEPA est sensible au bruit » est vrai, mais pas partout :
- au test, à accuracy propre égale, l'I-JEPA de 300 epochs (3 seeds) est 16 ± 4 pts sous LeJEPA sur les bruits, et dans la droite (−0,8) sur les 12 autres corruptions. Sa fragilité vise le bruit et lui seul. Même face au pire checkpoint de LeJEPA (epoch 25, 72,9 propre, 48,0 sur les bruits), il est 14 pts en dessous (34,3)
- l'I-JEPA de 100 epochs n'a pas cette fragilité : il est sur la droite de LeJEPA (−2,3 pts, dans la dispersion de 2,0). La fragilité apparaît en entraînant plus longtemps (chute à s1 de 5 à 32 pts entre 100 et 300 epochs), alors que LeJEPA s'améliore de 100 à 200 epochs (+4,6 sur la droite)
- sur les 12 corruptions qui ne sont pas du bruit, I-JEPA et LeJEPA sont sur la même droite à 1 pt près : à accuracy égale, l'objectif ne change rien à ces corruptions

Dans l'autre sens (entraîner sur un train bruité), c'est LeJEPA qui paie le plus : −9,8 pts sur le propre (−11 %) contre −4,4 à −5,3 (−7 %) pour I-JEPA. En échange, il devient très robuste au bruit (+15 pts au-dessus de la droite, invariance au bruit s5 de 0,85 à 0,91). C'est cohérent avec l'hypothèse de Mehdi : l'objectif prédictif d'I-JEPA ne peut pas prédire un bruit pixel par pixel, et l'ignore donc ; chez LeJEPA, un bruit figé dans l'image est en partie commun aux vues, donc en partie gardé. Ce n'est pas testé ici.

Ce qui reste confondu :
- **la taille de patch** : 4 chez LeJEPA (64 tokens, 48 pixels par token), 2 chez I-JEPA (256 tokens, 12 pixels). Un plongement de patch plus gros moyenne davantage le bruit, ça pourrait expliquer une partie des 16 pts. C'est le contrôle le plus utile : 2 runs en patch 2 (gradient checkpointing), ~7,5 h
- **les augmentations** : LeJEPA voit du flou, du jitter de couleur, de la solarisation ; I-JEPA ne voit que des recadrages. L'écart peut venir des vues plutôt que de l'objectif (ce qui serait déjà une réponse au « qu'est-ce qui rend robuste »)
- **la lecture des features** : token CLS chez LeJEPA, moyenne des tokens de patch chez I-JEPA
- **l'optimisation** : lr, wd, batch et planning différents ; seul le nombre d'epochs est aligné, à 100
- **les seeds** : I-JEPA 100 epochs et les deux I-JEPA bruités n'ont qu'une seed ; le LeJEPA 200 epochs aussi, et vient du code du pilote exp_0 (commit 61eb1d8)
- **la droite** : elle est tracée avec des checkpoints de LeJEPA en cours d'entraînement, pas des modèles indépendants
- réglés : la sonde (testée, ±0,3 pt), le test corrompu (le même CIFAR-10-C officiel, md5 vérifié), le bruit du train (même σ et même graine, autre ordre des images)
