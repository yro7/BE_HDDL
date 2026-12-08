# Prédire les pixels ou les embeddings ? De MAE à LeJEPA, ce qui rend l'auto-supervisé robuste aux images corrompues

Projet IMG1, « What makes a neural network robust to corrupted images? ». Groupe : Marin, Matthias, Mehdi.

[![Démo sur Hugging Face Spaces](https://img.shields.io/badge/Hugging%20Face-Spaces-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/spaces/Ykuzaa/ssl-robustesse-corruptions)


## La question et les trois méthodes

**Hypothèse de départ :** un modèle auto-supervisé dont la loss porte sur des représentations latentes apprend des features plus robustes au bruit qu'un modèle qui reconstruit des pixels. En effet, reconstruire les pixels force l'encodeur à conserver tout ce qui porte de la variance, bruit compris ([Balestriero & LeCun 2024](https://arxiv.org/abs/2402.11337)), tandis qu'une cible latente privilégie les composantes prédictives face au bruit ([Littwin et al. 2024](https://arxiv.org/abs/2407.03475) ; [Van Assel et al. 2025](https://arxiv.org/abs/2505.12477)).

On compare trois méthodes auto-supervisées : l'une reconstruit des pixels (**MAE**), et les deux autres opèrent dans l'espace latent (**I-JEPA** par prédiction de blocs masqués, **LeJEPA** par alignement de vues augmentées et régularisation isotrope SIGReg) :

| | MAE | I-JEPA | LeJEPA |
|---|---|---|---|
| **la loss compare** | les pixels des patches masqués | les embeddings des blocs masqués (encodeur cible EMA) | les embeddings de plusieurs vues augmentées, plus SIGReg |
| **encodeur** | ViT-S/8 | ViT-S/8 | ResNet-18 |
| **augmentations** | recadrage (0,2 à 1), retournement | recadrage (0,3 à 1) | recadrage, couleur, gris, flou, solarisation, retournement |
| **code** | officiel (Meta) | officiel (Meta) | exemple officiel, repris dans `ssl_kit` |
| **précision propre (sonde linéaire)** | 64,6 % | 70,6 % | 87,4 % |
| **dossiers d'expériences** | [`train_and_evaluate_on_corruptions`](experiments/train_and_evaluate_on_corruptions) (`mae`, `mae_latent`) | [`train_and_evaluate_on_corruptions`](experiments/train_and_evaluate_on_corruptions) (`ijepa`, `ijepa_pixels`) | [`train_and_evaluate_on_corruptions`](experiments/train_and_evaluate_on_corruptions) (`lejepa`), [`sigreg_and_robustness`](experiments/sigreg_and_robustness), [`color_jitter_and_robustness`](experiments/color_jitter_and_robustness) |

**Les trois pistes**, dans l'ordre de l'oral, auxquelles renvoient l'arborescence et les commandes ci-dessous :
- **Piste 1, entraîner sur des images corrompues** : une part `p` du train reçoit une corruption ; le modèle résiste-t-il mieux à cette corruption au test ? MAE, I-JEPA et LeJEPA ([`train_and_evaluate_on_corruptions`](experiments/train_and_evaluate_on_corruptions), `p > 0`).
- **Piste 2, prédire des embeddings plutôt que des pixels** : MAE contre I-JEPA, puis deux paires minimales qui n'échangent que la cible (`mae_latent`, `ijepa_pixels`), et une vérification sur les modèles publics ViT-H ([`exp_4_pretrained_vith`](annexes/exp_4_pretrained_vith)).
- **Piste 3, régulariser l'espace latent** : I-JEPA contre LeJEPA. Le poids λ de SIGReg n'explique pas la robustesse de LeJEPA au contraste et au brouillard ([`sigreg_and_robustness`](experiments/sigreg_and_robustness)) ; ses augmentations de couleur, si ([`color_jitter_and_robustness`](experiments/color_jitter_and_robustness)). Ce qui protège, ce sont des vues qui diffèrent par le contraste, pas le fait d'en voir au train ([`exp_5_exposure_vs_views`](annexes/exp_5_exposure_vs_views)).

> **Cadrage.** Les trois leviers que ces pistes font ressortir (train corrompu, cible latente plutôt que pixels, augmentations photométriques) n'expliquent pas 100 % de la robustesse : ce sont des mécanismes partiels, chacun spécifique à une famille de corruptions (bruits ou changements photométriques, sans couvrir les flous ni les corruptions numériques), aux côtés d'autres facteurs comme l'architecture ou la recette. Voir la synthèse complète dans [Executive_Summary.pdf](Executive_Summary.pdf).


## Où trouver quoi

```text
Executive_Summary.pdf                        synthèse écrite du projet (résultats, figures et limites)
oral/oral.ipynb                              soutenance : régénère les figures et vérifie les 178 chiffres des slides calculés depuis main
src/ssl_kit/                                 code commun : données, corruptions, entraînements, évaluation, métriques
experiments/                                 expériences du corps de la soutenance
  train_and_evaluate_on_corruptions/         Pistes 1 et 2 : train propre (p = 0) et corrompu (p > 0) pour MAE, I-JEPA,
                                             LeJEPA et les 2 contrôles de cible (mae_latent, ijepa_pixels)
  sigreg_and_robustness/                     Piste 3 : sensibilité de LeJEPA au poids λ de SIGReg
  color_jitter_and_robustness/               Piste 3 : ablation du ColorJitter sous LeJEPA (contraste & brouillard)
  noise_impact_on_embeddings/                Synthèse : déplacement des embeddings sous corruption (CPU, sans réentraînement)
annexes/                                     expériences complémentaires présentées en annexe
  exp_4_pretrained_vith/                     Piste 2 (validité externe) : MAE et I-JEPA ViT-H/14 publics
  exp_5_exposure_vs_views/                   Piste 3 : voir le contraste au train, sans ColorJitter, ne protège pas
demo/                                        démo interactive statique déployée sur Hugging Face Spaces
rapport/                                     sources LaTeX (Executive_Summary.tex)
scripts/                                     env.sh, py.sh, prepare_data.py, run_and_push.sh
tests/                                       suite de tests unitaires pytest (CPU rapides + GPU --runslow)
BIBLIOGRAPHY.md                              références principales du projet
```

- **Pour lire la synthèse écrite** : ouvrir [Executive_Summary.pdf](Executive_Summary.pdf).
- **Pour reproduire et vérifier la soutenance en quelques secondes (sans GPU)** : ouvrir [oral/oral.ipynb](oral/oral.ipynb).
- **Pour le détail d'une expérience (tableaux complets, protocole exact, notebooks d'analyse)** : ouvrir le `README.md` du dossier correspondant dans `experiments/` ou `annexes/`.
- **Les résultats légers (`train.json`, `log.jsonl`, `eval.json`) sont versionnés dans git** ; les checkpoints et caches de features vont sur `$HDDL_SCRATCH` (`/scratch/hddl` ou `.scratch/`). Les pistes exploratoires écartées sont sur la branche `archive`.


## Protocole d'évaluation commun

Tous les modèles sont entraînés sur Imagenette 128 px (200 epochs, batch 256, 2 seeds) et évalués de manière identique par `ssl_kit.evaluate` :
- **Backbone gelé** : une sonde linéaire (`LayerNorm + Linear`) et un kNN (`k = 20`, cosinus) sont appris uniquement sur le **train propre**. Toute perte sur image corrompue reflète uniquement la dérive des features du backbone.
- **Corruptions au test et au train** : évaluation sur le test propre et les 19 corruptions × 5 sévérités de Hendrycks & Dietterich (2019) (15 du benchmark + 4 de validation) ; pour les runs à train corrompu, une fraction `p ∈ {0,25 ; 0,5 ; 1}` du train reçoit une corruption figée (`gaussian_noise`, `impulse_noise`, `fog` ou `contrast`, sévérités 1, 3, 5) tirée avec la même seed pour tous les modèles.
- **Métriques principales** : **précision brute** et **rétention** (`(précision corrompue − 10 %) / (précision propre − 10 %)` du même modèle, 10 % étant le hasard sur 10 classes : 1 = toute la précision propre gardée, 0 = le hasard), qui compare sur un pied d'égalité des méthodes partant de précisions propres différentes, sans favoriser les moins précises quand elles tombent au hasard (`ssl_kit.metrics.robustness` calcule également les ratios `CE` et `Relative CE` lorsqu'on compare un modèle entraîné sur train corrompu à sa baseline saine).
- **Diagnostics géométriques** : invariance `cos(f(x), f(c(x)))` brute, normalisée par le plancher et centrée, CKA linéaire, RankMe, participation ratio, silhouette.


## Installation et tests

```bash
source scripts/env.sh                       # configure l'environnement et $HDDL_SCRATCH
uv sync                                     # installe les dépendances Python
bash scripts/py.sh scripts/prepare_data.py  # prépare Imagenette -> $HDDL_SCRATCH/data/imagenette/
```

**Sans GPU NVIDIA.** `pyproject.toml` prend torch sur l'index CUDA 12.8 de PyTorch, qui ne publie de wheels que pour Linux et Windows : sur Mac, `uv sync` échoue ; sur un PC sans GPU, il installe les wheels CUDA, qui tournent sur CPU. Les entraînements et les tests demandent un GPU (sans CUDA, `pytest` saute tous les tests). Pour relire l'oral, torch n'est pas nécessaire : `oral/oral.ipynb` tourne avec numpy, matplotlib, scipy et jupyter seuls.

```bash
pip install numpy matplotlib scipy jupyter
cd oral && jupyter nbconvert --to notebook --execute --inplace oral.ipynb
```

Lancer la suite de tests :

```bash
bash scripts/py.sh -m pytest tests             # tests unitaires rapides (GPU NVIDIA requis)
bash scripts/py.sh -m pytest tests --runslow   # inclut les tests GPU / checkpoints
```


## Reproduire l'oral, l'Executive Summary et les expériences

Régénérer toutes les figures des slides et exécuter les 178 vérifications numériques de l'oral depuis les JSON versionnés (CPU, quelques secondes) :

```bash
source scripts/env.sh && "$UV_PROJECT_ENVIRONMENT/bin/jupyter" nbconvert --to notebook --execute --inplace oral/oral.ipynb
```

Recompiler [Executive_Summary.pdf](Executive_Summary.pdf) depuis [rapport/Executive_Summary.tex](rapport/Executive_Summary.tex) (avec [`tectonic`](https://tectonic-typesetting.github.io) 0.17 dans le `PATH`, sans toucher à `name.cls` ; environ 6 s, aucun fichier auxiliaire laissé dans le dépôt ; sur la machine GPU du projet, tectonic est dans `/scratch/hddl/tools/bin/`) :

```bash
tectonic -X compile --outdir . rapport/Executive_Summary.tex
```

Relancer les entraînements et évaluations sur GPU (tout run déjà terminé est automatiquement sauté ; `--reeval` recalcule uniquement l'évaluation) :

```bash
# Pistes 1 & 2 : baselines propres (p = 0) et train corrompu fort (p = 1, sév. 5) des 3 méthodes
bash scripts/py.sh experiments/train_and_evaluate_on_corruptions/run.py --model mae ijepa lejepa --p 0 1 --severity 5

# Piste 1 : grille complète en p ∈ {0 ; 0,25 ; 0,5 ; 1} et sévérités {1, 3, 5} pour un modèle donné
bash scripts/py.sh experiments/train_and_evaluate_on_corruptions/run.py --model mae

# Piste 2 : les deux contrôles échangeant la cible (10 runs chacun)
bash scripts/py.sh experiments/train_and_evaluate_on_corruptions/run.py --model ijepa_pixels mae_latent

# Piste 3 : poids λ de SIGReg et ablation du ColorJitter sous LeJEPA
bash scripts/py.sh experiments/sigreg_and_robustness/run.py --seed 0 1
bash scripts/py.sh experiments/color_jitter_and_robustness/run.py --seed 0 1

# Annexe : vérification externe sur MAE et I-JEPA ViT-H/14 publics
bash scripts/py.sh annexes/exp_4_pretrained_vith/run.py

# Annexe : LeJEPA sans ColorJitter, la moitié du train au contraste figé
bash scripts/py.sh annexes/exp_5_exposure_vs_views/run.py --seed 0 1

# Synthèse : analyse d'invariance géométrique des embeddings (CPU)
bash scripts/py.sh experiments/noise_impact_on_embeddings/run.py
```


## Architecture de `ssl_kit`

Les trois méthodes respectent le même contrat dans `src/ssl_kit/` : un module exposant `Config` et `pretrain(cfg, ds, run)`, un réseau implémentant `features(x) -> (feat, emb)`, et des checkpoints relus uniformément par `models.load`.

```text
données ──► corrupt ──► pretrain / ijepa / mae ──► checkpoint
                                                       │
                                                   features (cache)
                                                       │
                     evaluate ──► metrics/probes, metrics/geometry ──► <run>.eval.json
                                  metrics/robustness               ◄── oral.ipynb & notebooks
```

| Module | Rôle |
|---|---|
| `data.py` | chargement du dataset `.npy` en mémoire GPU ; sous-ensembles déterministes pour la visualisation |
| `corrupt.py` | les 19 corruptions d'ImageNet-C (sévérités 1 à 5), tirage emboîté en `p` à seed fixe pour le train corrompu |
| `augment.py` | augmentations de vues LeJEPA exécutées en batch sur GPU |
| `models.py` | encodeurs LeJEPA (ResNet / ViT + projecteur), `save` / `load` unifiés, `Adapter` pour les ViT publics |
| `loss.py`, `pretrain.py` | loss LeJEPA (invariance multi-vues + SIGReg) et boucle d'entraînement |
| `ijepa.py` | I-JEPA (code officiel Meta dans `_ijepa/`, CC BY-NC 4.0) et contrôle `target="pixels"` (`ijepa_pixels`) |
| `mae.py` | MAE (code officiel Meta dans `_mae/`, CC BY-NC 4.0) et contrôle `target="latent"` (`mae_latent`) |
| `features.py` | extraction et cache disque des représentations du backbone gelé |
| `evaluate.py` | protocole commun : sondes sur train propre, évaluation sur test propre et 19 × 5 tests corrompus |
| `metrics/probes.py` | sonde linéaire (`LayerNorm + Linear`) et classifieur kNN |
| `metrics/geometry.py` | RankMe, participation ratio, statistique SIGReg, invariance, CKA linéaire, silhouette |
| `invariance.py` | calculs d'invariance : cosinus brut, normalisé par le plancher et centré ; ACP des centres de classe |
| `metrics/robustness.py` | calcul de la rétention, CE, Relative CE, mCE et Relative mCE |
| `metrics/spectrum.py` | profil fréquentiel des corruptions (fréquence moyenne et part haute fréquence) |
| `viz.py`, `attention.py` | projections t-SNE et cartes d'attention du token CLS |
| `runs.py` | gestion des chemins de runs, traçabilité git dans les JSON et file d'exécution (`Queue`) |
