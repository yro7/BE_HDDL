Expérience 1 :

Influence de données d'entraînement corrompues sur le backbone, pour trois méthodes (LeJEPA, I-JEPA, MAE) et deux contrôles qui échangent la cible du MAE et d'I-JEPA.

Une seule boucle pour tous les modèles : `run.py`, où `--model` choisit le pré-entraînement. Tout le reste (données, images corrompues, seeds, évaluation) est commun.

| `--model` | modèle | backbone | grille | analyse |
|---|---|---|---|---|
| `lejepa` | LeJEPA (SIGReg), recette du pilote | ResNet-18 | complète | [resultats_lejepa.ipynb](resultats_lejepa.ipynb) (test propre), [test_corrompu_lejepa.ipynb](test_corrompu_lejepa.ipynb) (test corrompu) |
| `ijepa` | I-JEPA, recette officielle | ViT-S/8 | complète | [resultats_ijepa.ipynb](resultats_ijepa.ipynb) |
| `mae` | MAE, recette officielle | ViT-S/8 | complète | [resultats_mae.ipynb](resultats_mae.ipynb), qui compare les trois méthodes |
| `ijepa_pixels` | contrôle : I-JEPA avec une cible en pixels | ViT-S/8 | figure principale | [resultats_ijepa_pixels.ipynb](resultats_ijepa_pixels.ipynb) |
| `mae_latent` | contrôle : MAE avec une cible latente | ViT-S/8 | figure principale | [resultats_mae_latent.ipynb](resultats_mae_latent.ipynb), qui lit les deux paires |

Grille complète : 4 corruptions × sévérités 1, 3, 5 × p ∈ {0,25 ; 0,5 ; 1} × 2 seeds = 72 runs, plus la baseline p = 0 (2 seeds). Figure principale : la baseline et les 4 corruptions à p = 1, sévérité 5, soit 10 runs.


Idée :

Prendre les corruptions de https://arxiv.org/pdf/1903.12261
(Benchmarking Neural Network Robustness to Common Corruptions and Perturbations)

Entraîner chaque modèle from scratch sur Imagenette 128 px (le dataset retenu par le pilote), avec une fraction p des images d'entraînement corrompues par une seule corruption, à une sévérité donnée.
On corrompt le dataset de base une fois pour toutes, sans toucher à la pipeline d'entraînement (augmentations, loss).

```
for model in models:
  for corruption in corruptions:
    for severity in severities:
      for p in ps:
        model.train(fraction p du train corrompue par corruption à severity)
        model.eval(test propre, 19 x 5 tests corrompus)
```


Hypothèse (LeJEPA) :

La loss de LeJEPA rend le modèle invariant à ce qui change entre les vues d'une même image.
Une corruption figée dans le dataset est présente dans toutes les vues de l'image, donc rien ne pousse le modèle à l'ignorer : il risque de l'encoder comme du signal.
C'est l'inverse du résultat de https://arxiv.org/pdf/2505.12477, où le bruit tiré à la volée dans l'augmentation améliore les représentations.

On s'attend donc à une dégradation quand p et la sévérité augmentent.
À regarder : est-ce que ça dépend de la famille de corruption ? (bruit haute fréquence vs brouillard / contraste, cf Yin et al. 2019, https://arxiv.org/abs/1906.08988)
Puis, avec I-JEPA et le MAE : prédire les pixels (MAE) au lieu de représentations (I-JEPA) change-t-il la robustesse ? C'est le test de l'ingrédient de JEPA : on lui enlève la prédiction dans l'espace latent et on regarde ce qui reste.


Corruption du dataset :

- corruptions utilisées : 4 des 15 du benchmark de Hendrycks. Deux bruits (gaussian_noise, impulse_noise) et deux corruptions basse fréquence (fog, contrast)
- shot_noise écarté : bruit de Poisson, quasi identique à gaussian_noise à ces niveaux
- une seule corruption et une seule sévérité par run
- on tire une fraction p des images du train (seed fixée, `DRAW_SEED`). Ce sont les mêmes images pour tous les modèles, corruptions, sévérités et seeds d'entraînement, et le tirage est emboîté en p (les images corrompues à p = 0,25 le sont aussi à p = 0,5)
- le tirage vient d'une seed fixée : il se recalcule à l'identique (un test l'épingle), pas besoin de le sauvegarder
- les benchmarks corrompus (CIFAR-10-C, ImageNet-C...) ne couvrent que le test, donc on génère nous-mêmes le train corrompu avec le code du papier (copie patchée d'`imagecorruptions`, dans `src/ssl_kit/_imagecorruptions/`)
- p = 0 == la baseline, commune à toutes les corruptions et sévérités


Les modèles :

LeJEPA (`lejepa`) : ResNet-18, la recette du pilote (README racine), 200 epochs, batch 256.

I-JEPA (`ijepa`, Assran et al. 2023, https://arxiv.org/abs/2301.08243), code officiel de Meta copié dans `src/ssl_kit/_ijepa/` (licence CC BY-NC 4.0) :
- un encodeur de contexte et un prédicteur appris, un encodeur cible en moyenne mobile (EMA). La loss compare, dans l'espace latent, les blocs masqués prédits à ceux de l'encodeur cible. Pas de SIGReg, pas de vues multiples
- ViT-S/8 à 128 px : grille 16 x 16, celle d'ImageNet 224 px en patch 14, donc les échelles de masques officielles s'appliquent telles quelles
- recette officielle de Meta, sauf epochs et batch, pris à LeJEPA (200, 256) pour la comparaison ; lr mis à l'échelle du batch (1,25e-4)
- augmentation officielle : un recadrage aléatoire, rien d'autre
- on évalue l'encodeur cible, moyenne des tokens (papier, annexe A.1)
- vérifié contre le code officiel (`tests/test_ijepa.py`) : init, loss, schedules (lr, weight decay, EMA) et mise à jour EMA identiques à ceux de `train.py` et `helper.py` de Meta. A/B de bout en bout contre la boucle officielle : pas fait

MAE (`mae`, He et al. 2022, https://arxiv.org/abs/2111.06377), code officiel de Meta copié dans `src/ssl_kit/_mae/` (licence CC BY-NC 4.0) :
- un encodeur qui ne voit que 25 % des patches, un décodeur qui reconstruit les pixels des patches masqués. Loss : erreur quadratique sur les patches masqués, pixels normalisés par patch
- même encodeur que I-JEPA : ViT-S/8 à 128 px, grille 16 x 16
- recette officielle de Meta, sauf epochs et batch, pris à LeJEPA et I-JEPA (200, 256) ; lr de base 1,5e-4 mis à l'échelle du batch, warmup 10 epochs (même fraction que les 40 sur 800 du papier)
- augmentation officielle : recadrage aléatoire (échelle 0,2 à 1) et retournement horizontal
- on évalue la moyenne des tokens de l'encodeur sur l'image entière, sans masque, comme pour I-JEPA
- vérifié contre le code officiel (`tests/test_mae.py`) : construction, loss à masque donné, schedule du lr, groupes de weight decay identiques à ceux de `models_mae.py`, `lr_sched.py` et `main_pretrain.py`. Modèle contre le code officiel exécuté avec timm 0.3.2, mêmes poids : init identique bit à bit, loss à 2e-7, gradients à 1e-6 en relatif. A/B de la boucle contre la boucle officielle (fp16, GradScaler), mêmes batches et mêmes masques, 40 epochs : écart de loss d'au plus 1,6e-3. Écarts : bfloat16 au lieu de fp16 avec loss scaler, pas d'entraînement distribué
- sept runs à p = 0,25 (fog et contrast, sévérités 3 et 5) ont été entraînés deux fois en parallèle par erreur de lancement : leurs `log.jsonl` sont abîmés, leurs résultats sont cohérents avec leurs voisins

Les deux contrôles. Le MAE et I-JEPA diffèrent par deux choses à la fois : ce qu'ils prédisent (des pixels ou des embeddings) et leur recette (masques, recadrage, décodeur, schedules, encodeur EMA). Deux paires minimales les séparent :

|  | cible en pixels | cible latente |
|---|---|---|
| recette du MAE | `mae` | **`mae_latent`** |
| recette d'I-JEPA | **`ijepa_pixels`** | `ijepa` |

- `ijepa_pixels` (`ijepa.Config(target="pixels")`) : le prédicteur régresse les pixels des blocs masqués, normalisés patch par patch (la cible `norm_pix_loss` du MAE), au lieu des tokens de l'encodeur cible ; même smooth L1. Seule la dernière couche du prédicteur change (192 sorties au lieu de 384). L'encodeur EMA ne donne plus la cible mais reste mis à jour, et c'est toujours lui qu'on évalue. Vérifié (`tests/test_ijepa.py`) : mêmes poids initiaux qu'I-JEPA à seed égale sauf cette couche, cible égale à celle du MAE (à 0,3 % près : variance biaisée au lieu de non biaisée)
- `mae_latent` (`mae.Config(target="latent")`) : le décodeur régresse, sur les patches masqués, les tokens d'une copie EMA de l'encodeur qui voit toute l'image, après une LayerNorm (la cible d'I-JEPA). La copie EMA suit le schedule d'I-JEPA (momentum de 0,996 à 1) et ne sert qu'à donner la cible. Seule la dernière couche du décodeur change (384 sorties au lieu de 192) ; on évalue l'encodeur en ligne, comme pour le MAE. Vérifié (`tests/test_mae.py`) : mêmes poids initiaux que le MAE sauf cette couche, gradients hors de la copie EMA, et les checkpoints du MAE se chargent toujours
- lecture : si les deux échanges déplacent la robustesse dans le même sens, l'effet de la cible ne dépend pas de la recette ; sinon, la cible et la recette interagissent


Évaluation :

Tout passe par le protocole commun (README racine) : backbone gelé, sonde linéaire et kNN entraînés sur le train propre, appliqués au test propre et aux 19 x 5 tests corrompus (CE, Relative CE, mCE). Pour les ViT, les features du test sont aussi enregistrées toutes les 10 epochs (espace latent au cours de l'entraînement).
LeJEPA a d'abord été évalué sur le test propre seul. Son test corrompu a été ajouté après coup avec la même fonction `evaluate` (`run.py --model lejepa --reeval`, sans réentraîner) : les 10 runs de la figure principale d'abord, puis les 64 autres le 2026-12-06. Leur précision propre (sonde linéaire, kNN) a bougé de 0,03 point au plus, une image sur 3925 : le calcul sur GPU n'est pas exactement déterministe.
À regarder en priorité : précision propre et corrompue en fonction de p et de la sévérité, rétention (précision corrompue ÷ précision propre), structure de l'espace latent (statistique SIGReg, RankMe, participation ratio, silhouette, CKA contre la baseline).


Résultats :

LeJEPA, sonde linéaire, points perdus sur le test propre par rapport à la baseline (87,4 %), moyenne des 2 seeds ([resultats_lejepa.ipynb](resultats_lejepa.ipynb)) :

| corruption | p = 0,25, sév. 5 | p = 1, sév. 1 | p = 1, sév. 3 | p = 1, sév. 5 |
|---|---|---|---|---|
| gaussian_noise | −1,2 | −1,2 | −2,8 | −7,7 |
| impulse_noise | −1,2 | −1,3 | −2,5 | −6,8 |
| fog | −1,1 | −3,6 | −5,0 | −7,9 |
| contrast | −1,6 | −2,5 | −6,4 | −45,1 |

1. La dégradation augmente avec p et avec la sévérité, pour les 4 corruptions. Presque tout se joue à p = 1 : à p = 0,25, rien ne dépasse 1,6 point, dans le bruit entre seeds.
2. À faible sévérité, fog et contrast coûtent plus que les bruits.
3. À précision égale, l'espace latent n'a pas la même forme : avec fog 5, une ou deux directions portent presque toute la variance (participation ratio de 1 à 3, contre environ 17 pour les bruits).
4. contrast 5 à p = 1 empêche l'apprentissage : la loss ne descend jamais (42 % de sonde linéaire).

Sur le test corrompu ([test_corrompu_lejepa.ipynb](test_corrompu_lejepa.ipynb)) : entraîné sur un bruit, LeJEPA devient presque insensible à ce bruit et aux autres bruits, mais perd sur la météo et le numérique ; son mCE reste autour de 100.

Les trois méthodes ([resultats_mae.ipynb](resultats_mae.ipynb), résumé dans le README racine) : entraîné sur du bruit gaussien (p = 1, sévérité 5), I-JEPA devient robuste à ce bruit (57 % sur le test bruité, contre 28 % sans), le MAE non (18 %, contre 17 %).

Les deux contrôles (10 runs chacun, moyennes de 2 seeds ; rétention = précision corrompue ÷ précision propre, moyenne des sévérités 1 à 5) :

|  | MAE | MAE latent | I-JEPA pixels | I-JEPA |
|---|---|---|---|---|
| précision propre | 64,6 % | 68,2 % | 66,1 % | 70,6 % |
| rétention, 15 corruptions | 61,1 % | 63,4 % | 73,2 % | 73,4 % |
| rétention, bruit | 47,9 % | 54,5 % | 61,5 % | 72,3 % |
| rétention, flou | 58,6 % | 66,6 % | 81,1 % | 79,5 % |
| rétention, météo | 63,5 % | 54,5 % | 67,6 % | 60,8 % |
| entraîné sur bruit gaussien : gain sur ce bruit (sév. 5) | +0,7 | +29,0 | +27,3 | +28,7 |
| entraîné sur bruit impulsionnel : gain sur ce bruit (sév. 5) | +17,8 | +12,4 | +28,0 | +28,6 |

- en moyenne, I-JEPA pixels retient autant qu'I-JEPA : l'écart moyen avec le MAE vient de la recette, pas de la cible
- la cible change le profil, dans les deux recettes : la cible latente gagne sur les bruits et perd sur les corruptions photométriques. Son effet croît avec la fréquence de la corruption (Spearman ρ = +0,83 dans la recette d'I-JEPA, +0,66 dans celle du MAE), et les deux effets se ressemblent corruption par corruption (ρ = +0,47, p = 0,04) ([figure](results/figures/mae_latent/fig_cible_deux_recettes.png)). Seule différence : les flous, où la cible latente aide le MAE mais pas I-JEPA. L'effet de la recette, lui, ne suit pas la fréquence (ρ = +0,34, p = 0,2) et fait surtout l'écart sur les flous (+22 points) ([figure](results/figures/ijepa_pixels/fig6_cible_et_recette_vs_frequence.png))
- entraîné sur du bruit gaussien, seule la combinaison cible en pixels et recette du MAE n'apprend pas à ignorer le bruit (+0,7, contre +27 à +29 pour les trois autres) : la cible et la recette interagissent ([figure](results/figures/mae_latent/fig6_deux_paires_minimales.png)). À nuancer : c'est propre à la sévérité 5 (en moyenne sur les sévérités 1 à 5, le MAE gagne aussi 13,5 points, le MAE latent 21,3), et sur le bruit impulsionnel le MAE gagne plus que le MAE latent
- pas d'effondrement avec la cible latente : la sonde en ligne des baselines du MAE latent finit à 69,5 % (MAE : 68,9 %)

Réponse : ni la cible seule, ni la recette seule. Au test, l'effet de la cible ne dépend pas de la recette ; à l'entraînement, la cible et la recette interagissent.

Limites : 2 seeds, un seul dataset, une seule recette par méthode ; LeJEPA a un autre backbone (ResNet-18) que le MAE et I-JEPA (ViT-S/8).

Les figures et les chiffres de l'oral sont refaits par `oral/oral.ipynb`.


Relancer :

```bash
bash scripts/py.sh experiments/exp_1_corrupted_train/run.py --model mae --p 0                        # les baselines d'abord
bash scripts/py.sh experiments/exp_1_corrupted_train/run.py --model mae --p 1 --severity 5           # le minimum pour la figure principale
bash scripts/py.sh experiments/exp_1_corrupted_train/run.py --model mae                              # toute la grille
bash scripts/py.sh experiments/exp_1_corrupted_train/run.py --model ijepa_pixels mae_latent           # les deux contrôles, 10 runs chacun
```

`--model` est obligatoire ; `--corruption`, `--severity`, `--p`, `--seed` restreignent la grille. Un run fait environ 10 min pour LeJEPA sur une L40S, 25 à 30 min pour les ViT sur une H100 (évaluation sur les tests corrompus comprise), environ 55 min pour I-JEPA pixels sur une L40S.

`spectre_corruptions.py` mesure le contenu fréquentiel de chacune des 19 x 5 corruptions du test (sur 512 images, CPU, quelques minutes) et l'écrit dans `results/spectre_corruptions.json`, que lisent les notebooks du MAE et des contrôles.

```bash
bash scripts/py.sh experiments/exp_1_corrupted_train/spectre_corruptions.py
```


Fichiers :

- `results/runs/<model>/<run>.{train.json,log.jsonl,eval.json}` : config et commit, courbes par epoch, métriques
- `results/tsne/lejepa/`, `results/figures/<model>/` : écrits par les notebooks
- checkpoints et cache de features (éphémères) : `$HDDL_RUNS/exp_1_corrupted_train/<model>/<run>/`

Historique : ces cinq modèles étaient cinq expériences, fusionnées le 2026-12-06 sans réentraîner (mêmes configs, même tirage, mêmes noms de runs) : exp 1 = `lejepa`, exp 3 = `ijepa`, exp 4 = `mae`, exp 5 = `ijepa_pixels`, exp 6 = `mae_latent`. Les `train.json` et `eval.json` gardent les commits et les chemins d'origine.
