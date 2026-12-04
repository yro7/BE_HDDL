# HDDL: how did the JEPA architecture become robust to image corruptions?

Projet IMG1 (« What makes a neural network robust to corrupted images? »), restreint à LeJEPA sur des images.
On entraîne LeJEPA from scratch, et on abîme les images de deux façons :

- `experiments/training_corruption/` : une partie des images **d'entraînement**. Que devient le backbone ? (évalué sur le test propre)
- `experiments/test_corruption/` : les images **encodées après l'entraînement** (train propre, test corrompu). Le backbone les encode-t-il de façon stable, et qu'est-ce qui dans la recette en décide ?

Groupe : Marin, Matthias, Mehdi.


## Organisation du dépôt

```
src/lejepa_kit/           le code commun : entraînement, corruptions, évaluation, métriques
experiments/
  exp_0_pilote/           choix du dataset, du modèle et des recettes (README seulement)
  training_corruption/    train set abîmé -> effet sur le backbone (test propre)
    exp_1_noise_effect/   corruptions de Hendrycks figées dans le train
    exp_2_backdoor/       backdoors à petit p (travail préliminaire)
  test_corruption/        train propre -> robustesse aux images abîmées au test
    exp_1_baseline/       la recette inchangée, référence du dossier (runs faits)
scripts/                  env.sh (chemins), py.sh (lance un script avec le bon environnement)
tests/                    tests unitaires du kit (pytest)
rapport/                  rapport LaTeX
EVALUATION.md             comment la littérature évalue un backbone SSL, et ce qu'on en garde
BIBLIOGRAPHY.md           papiers lus
```

Chaque expérience a un `run.py` court qui ne fait qu'appeler le kit, et un dossier `results/` commité (JSON de chaque run).
Les checkpoints et les caches vont sur `$HDDL_SCRATCH` (`/scratch/hddl` si le dossier existe, `.scratch/` sinon), jamais dans git.


## Installation

```bash
source scripts/env.sh   # chemins : venv, caches, checkpoints sur $HDDL_SCRATCH
uv sync                 # torch cu128, timm, scikit-learn, imagecorruptions...
```

Données : Imagenette 160 px (fast.ai), convertie en tableaux uint8 dans `$HDDL_SCRATCH/data/imagenette/{train,test}_{x,y}.npy` :

```bash
bash scripts/py.sh src/prepare_data.py imagenette
```

Tests :

```bash
bash scripts/py.sh -m pytest tests             # rapides
bash scripts/py.sh -m pytest tests --runslow   # + ceux qui demandent le GPU ou le checkpoint du pilote
```


## Architecture de `lejepa_kit`

Le principe : seul `features.py` touche au réseau pour l'évaluation. Il extrait les features du backbone gelé une fois, les met en cache, et toutes les métriques travaillent ensuite sur ces tenseurs.

```
données ──► corrupt / backdoor ──► pretrain ──► checkpoint
                                                    │
                                                features (cache)
                                                    │
                            evaluate ──► metrics/probes, metrics/geometry ──► <run>.eval.json
                            viz      ──► t-SNE
```

| Module | Rôle |
|---|---|
| `data.py` | charge un dataset `.npy` entier sur le GPU ; sous-ensembles à seed fixe (toujours les mêmes images pour les figures) |
| `augment.py` | augmentations LeJEPA calculées en batch sur GPU (crop, color jitter, grayscale, blur, solarisation, flip) |
| `models.py` | `Encoder` = backbone (ResNet torchvision ou ViT timm) + projecteur. Contrat commun : `features(x) -> (feat, emb)`, on évalue `feat` |
| `loss.py` | loss LeJEPA : invariance entre vues + SIGReg, reprise de l'exemple officiel |
| `pretrain.py` | boucle d'entraînement (`Config` = recette du pilote) : log par epoch, checkpoint, `train.json` en dernier |
| `corrupt.py` | les 19 corruptions de Hendrycks & Dietterich (15 du benchmark + 4 de validation), sévérités 1 à 5. Tire une fraction p du train à corrompre, construit les tests corrompus. Chaque image est reproductible depuis sa seed, et la copie patchée de `imagecorruptions` marche avec numpy 2 |
| `backdoor.py` | triggers (CTRL en fréquence, patch BadNets) et attack success rate, pour l'exp 2 |
| `features.py` | extraction des features d'un backbone gelé, cache disque invalidé si le checkpoint change |
| `evaluate.py` | protocole commun : sonde linéaire et kNN entraînés sur le train propre, appliqués au test propre et (sauf `clean_only`) aux 19 × 5 tests corrompus |
| `metrics/probes.py` | sonde linéaire (LayerNorm + Linear), kNN (k = 20, cosinus) ; la recette est écrite dans chaque JSON |
| `metrics/geometry.py` | espace latent : RankMe, participation ratio, statistique SIGReg, invariance cos(f(x), f(c(x))), CKA linéaire, silhouette |
| `viz.py` | t-SNE du test, propre ou propre + corrompu |
| `runs.py` | où un run écrit (`Run`), commit git dans chaque JSON, file de runs qui saute ceux déjà faits (`Queue`) |

Recette fixée par le pilote ([experiments/exp_0_pilote/README.md](experiments/exp_0_pilote/README.md)) : Imagenette 128 px, ResNet-18, 200 epochs, AdamW lr 2e-3, batch 256, 4 vues, λ = 0.02.
Un run fait environ 10 min sur une L40S.


## training_corruption, exp 1 : un train set corrompu abîme-t-il le backbone ?

Détails : [experiments/training_corruption/exp_1_noise_effect/README.md](experiments/training_corruption/exp_1_noise_effect/README.md).

**Question.** On entraîne LeJEPA avec une fraction p des images du train corrompues, la corruption étant figée dans le dataset (et donc présente dans toutes les vues d'une image). La recette d'entraînement ne change pas. Que devient le backbone ?

**Hypothèse.** LeJEPA apprend à ignorer ce qui change d'une vue à l'autre. Une corruption figée ne change pas entre les vues, donc rien ne pousse le modèle à l'ignorer : on s'attend à une dégradation qui augmente avec p et la sévérité.

**Grille.**
- corruptions : `gaussian_noise`, `impulse_noise` (bruits haute fréquence), `fog`, `contrast` (basse fréquence)
- sévérités 1, 3, 5 ; p ∈ {0.25, 0.5, 1} ; 2 seeds
- 72 runs, plus la baseline p = 0 (2 seeds) commune à toutes les conditions, soit environ 12 h de GPU
- les images corrompues sont tirées une fois (seed fixe) : ce sont les mêmes pour toutes les conditions, et le tirage est emboîté en p

**Évaluation.** Backbone gelé, sur le test **propre** : sonde linéaire, kNN, et géométrie de l'espace latent (RankMe, participation ratio, silhouette, CKA contre la baseline).

**Relancer.**

```bash
bash scripts/py.sh experiments/training_corruption/exp_1_noise_effect/run.py                          # toute la grille
bash scripts/py.sh experiments/training_corruption/exp_1_noise_effect/run.py --corruption fog --p 1   # une partie
bash scripts/py.sh experiments/training_corruption/exp_1_noise_effect/run.py --reeval                 # refait les évals sans réentraîner
```

Un run déjà terminé est sauté. Les résultats vont dans `experiments/training_corruption/exp_1_noise_effect/results/runs/` (`<run>.train.json`, `<run>.log.jsonl`, `<run>.eval.json`).

**Analyse.**
- [resultats.ipynb](experiments/training_corruption/exp_1_noise_effect/resultats.ipynb) : les figures et le bilan, à partir des JSON seuls (pas besoin de GPU)
- [test_corrompu.ipynb](experiments/training_corruption/exp_1_noise_effect/test_corrompu.ipynb) : les mêmes modèles évalués sur le test corrompu (CE, Relative CE), pour savoir si avoir vu une corruption rend plus robuste à celle-ci. Bilan à écrire

**Résultats.** Sonde linéaire, points perdus par rapport à la baseline (87.4 %), moyenne des 2 seeds :

| corruption | p = 0.25, sév. 5 | p = 1, sév. 1 | p = 1, sév. 3 | p = 1, sév. 5 |
|---|---|---|---|---|
| gaussian_noise | −1.2 | −1.2 | −2.8 | −7.7 |
| impulse_noise | −1.2 | −1.3 | −2.5 | −6.8 |
| fog | −1.1 | −3.6 | −5.0 | −7.9 |
| contrast | −1.6 | −2.5 | −6.4 | −45.1 |

1. La dégradation augmente avec p et avec la sévérité, pour les 4 corruptions.
2. Presque tout se joue à p = 1. À p = 0.25, rien ne dépasse 1.6 point, ce qui reste dans le bruit entre seeds (0.4 point en moyenne, 1.7 au max).
3. À faible sévérité, fog et contrast coûtent plus que les bruits.
4. À accuracy égale, l'espace latent n'a pas la même forme. Avec fog 5, une ou deux directions portent presque toute la variance (participation ratio de 1 à 3, contre environ 17 pour les bruits), mais l'information de classe est toujours là.
5. contrast 5 à p = 1 empêche l'apprentissage : la loss ne descend jamais, et on finit à 42 % de sonde linéaire, à peine au-dessus d'un réseau jamais entraîné (37 à 40 %).

Limites : 2 seeds, un seul dataset, un seul backbone, une seule recette.
