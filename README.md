# Prédire les pixels ou les embeddings ? De MAE à LeJEPA, ce qui rend l'auto-supervisé robuste aux images corrompues

Projet IMG1, « What makes a neural network robust to corrupted images? ». Groupe : Marin, Matthias, Mehdi.

[![Démo sur Hugging Face Spaces](https://img.shields.io/badge/Hugging%20Face-Spaces-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/spaces/Ykuzaa/ssl-robustesse-corruptions)


## La question et les trois méthodes

**Hypothèse de départ :** un modèle auto-supervisé dont la loss porte sur des représentations latentes apprend des features plus robustes aux corruptions qu'un modèle qui reconstruit des pixels — car reconstruire les pixels force l'encodeur à conserver tout ce qui porte de la variance, bruit compris ([Balestriero & LeCun 2024](https://arxiv.org/abs/2402.11337)), tandis qu'une cible latente privilégie les composantes prédictives face au bruit ([Littwin et al. 2024](https://arxiv.org/abs/2407.03475) ; [Van Assel et al. 2025](https://arxiv.org/abs/2505.12477)).

On compare trois méthodes auto-supervisées — l'une qui reconstruit des pixels (**MAE**), et deux qui opèrent dans l'espace latent (**I-JEPA** par prédiction de blocs masqués, **LeJEPA** par alignement de vues augmentées et régularisation isotrope SIGReg) :

| | MAE | I-JEPA | LeJEPA |
|---|---|---|---|
| **la loss compare** | les pixels des patches masqués | les embeddings des blocs masqués (encodeur cible EMA) | les embeddings de plusieurs vues augmentées, plus SIGReg |
| **encodeur** | ViT-S/8 | ViT-S/8 | ResNet-18 |
| **augmentations** | recadrage (0,2 à 1), retournement | recadrage (0,3 à 1) | recadrage, couleur, gris, flou, solarisation, retournement |
| **code** | officiel (Meta) | officiel (Meta) | exemple officiel, repris dans `ssl_kit` |
| **précision propre (sonde linéaire)** | 64,6 % | 70,6 % | 87,4 % |
| **dossiers d'expériences** | [`train_and_evaluate_on_corruptions`](experiments/train_and_evaluate_on_corruptions) (`mae`, `mae_latent`) | [`train_and_evaluate_on_corruptions`](experiments/train_and_evaluate_on_corruptions) (`ijepa`, `ijepa_pixels`) | [`train_and_evaluate_on_corruptions`](experiments/train_and_evaluate_on_corruptions) (`lejepa`), [`sigreg_and_robustness`](experiments/sigreg_and_robustness), [`color_jitter_and_robustness`](experiments/color_jitter_and_robustness) |


## Executive summary

![MAE, I-JEPA et LeJEPA face aux 4 corruptions de la grille](experiments/train_and_evaluate_on_corruptions/results/figures/mae/fig4_mae_ijepa_lejepa_sain_bruite.png)

*Précision de la sonde linéaire selon la sévérité du test (0 = propre). Pointillés : modèle entraîné sur images propres (`p = 0`). Traits pleins : modèle entraîné sur la corruption testée (`p = 1`, sév. 5). En bas : rétention (`précision corrompue / précision propre` du modèle sain). Moyenne de 2 seeds.*

- **Constat au test & Piste 1 — Corrompre le train** → [`experiments/train_and_evaluate_on_corruptions/`](experiments/train_and_evaluate_on_corruptions)
  Entraînés sur images propres, le MAE garde en moyenne 61 % de sa précision sur les 15 corruptions du benchmark, I-JEPA 73 % et LeJEPA 78 %. Exposer le train à un bruit fort (`p = 1`, sév. 5) apprend à I-JEPA (28 % → 57 %) et LeJEPA (32 % → 76 %) à l'ignorer, mais coûte 6 à 8 points sur images propres ; un bruit léger (sév. 1, `p = 0,5`) offre en revanche +9,5 à +16 points sur test bruité sans perdre plus de 1 point au propre. Sur le brouillard et le contraste, corrompre le train n'aide pratiquement que LeJEPA sur le brouillard.
- **Piste 2 — Cible en pixels ou cible latente ?** → [`experiments/train_and_evaluate_on_corruptions/`](experiments/train_and_evaluate_on_corruptions) & [`annexes/exp_4_pretrained_vith/`](annexes/exp_4_pretrained_vith)
  Pour séparer l'effet de la cible de celui de la recette, deux contrôles échangent uniquement la cible à poids initiaux identiques (`mae_latent` et `ijepa_pixels`). Dans les deux recettes, passer en cible latente améliore la rétention aux bruits haute fréquence (+8 points côté MAE, +11 points côté I-JEPA sur bruit gaussien ; Spearman `ρ = +0,66` et `+0,83` avec la fréquence) mais dégrade la tenue aux changements photométriques : l'écart moyen global entre MAE et I-JEPA vient donc autant de la recette que de la cible. Le même écart au bruit se retrouve sur des modèles publics ViT-H/14 pré-entraînés sur ImageNet (49 % vs 69 %).
- **Piste 3 — Pourquoi LeJEPA tient-il contraste et brouillard ?** → [`experiments/sigreg_and_robustness/`](experiments/sigreg_and_robustness), [`experiments/color_jitter_and_robustness/`](experiments/color_jitter_and_robustness) & [`annexes/exp_5_backdoor_lambda/`](annexes/exp_5_backdoor_lambda)
  Varier le poids `λ ∈ {0,005 ; 0,02 ; 0,08}` de SIGReg change la dimensionnalité effective de l'espace latent (de 8 à 20 directions), mais pas la rétention aux corruptions communes (94–95 % sur le contraste), tout en divisant par 5 la réussite d'un backdoor. En revanche, retirer le `ColorJitter` des vues d'entraînement fait chuter la rétention de LeJEPA au contraste de 95 % à 41 % et au brouillard de 79 % à 48 % (au niveau d'I-JEPA) : ce sont bien ses augmentations photométriques, et ni SIGReg ni le ResNet-18 seul, qui expliquent cette tenue.
- **Synthèse — Le mécanisme géométrique** → [`experiments/noise_impact_on_embeddings/`](experiments/noise_impact_on_embeddings)
  Une fois retiré le plancher d'anisotropie propre à chaque architecture (`cos(f(x), f(y))` de 0,36 chez LeJEPA à 0,80 chez MAE entre deux images sans rapport), le cosinus corrigé entre une image propre et sa version corrompue prédit le classement de rétention des 5 modèles dans **99 % des 95 conditions** (Spearman moyen `ρ = +0,75`, contre `+0,27` en brut).

**Limites principales :** entraînements from scratch sur Imagenette 128 px (200 epochs, 2 seeds) ; différence d'architecture entre LeJEPA (ResNet-18) et MAE / I-JEPA (ViT-S/8) ; évaluation par sonde linéaire sur backbone gelé uniquement (sans fine-tuning).


## Où trouver quoi

```text
oral/oral.ipynb                              soutenance complète : régénère chaque figure et vérifie les 157 chiffres des slides
src/ssl_kit/                                 code commun : données, corruptions, entraînements, évaluation, métriques
experiments/                                 expériences du corps de la soutenance
  train_and_evaluate_on_corruptions/         Pistes 1 et 2 : train propre (p = 0) et corrompu (p > 0) pour MAE, I-JEPA,
                                             LeJEPA et les 2 contrôles de cible (mae_latent, ijepa_pixels)
  sigreg_and_robustness/                     Piste 3 : sensibilité de LeJEPA au poids λ de SIGReg
  color_jitter_and_robustness/               Piste 3 : ablation du ColorJitter sous LeJEPA (contraste & brouillard)
  noise_impact_on_embeddings/                Synthèse : déplacement des embeddings sous corruption (CPU, sans réentraînement)
annexes/                                     expériences complémentaires présentées en annexe
  exp_4_pretrained_vith/                     Piste 2 (validité externe) : MAE et I-JEPA ViT-H/14 publics
  exp_5_backdoor_lambda/                     Piste 3 (annexe) : dose-réponse de λ face à un backdoor sous LeJEPA
demo/                                        démo interactive statique déployée sur Hugging Face Spaces
rapport/                                     sources LaTeX du rapport écrit
scripts/                                     env.sh, py.sh, prepare_data.py, run_and_push.sh
tests/                                       suite de tests unitaires pytest (CPU rapides + GPU --runslow)
BIBLIOGRAPHY.md                              références principales du projet
```

- **Pour reproduire et vérifier la soutenance en quelques secondes (sans GPU)** : ouvrir [oral/oral.ipynb](oral/oral.ipynb).
- **Pour le détail d'une expérience (tableaux complets, protocole exact, notebooks d'analyse pour le rapport)** : ouvrir le `README.md` du dossier correspondant dans `experiments/` ou `annexes/`.
- **Les résultats légers (`train.json`, `log.jsonl`, `eval.json`) sont versionnés dans git** ; les checkpoints et caches de features vont sur `$HDDL_SCRATCH` (`/scratch/hddl` ou `.scratch/`). Les pistes exploratoires écartées sont sur la branche `archive`.


## Protocole d'évaluation commun

Tous les modèles sont entraînés sur Imagenette 128 px (200 epochs, batch 256, 2 seeds) et évalués de manière identique par `ssl_kit.evaluate` :
- **Backbone gelé** : une sonde linéaire (`LayerNorm + Linear`) et un kNN (`k = 20`, cosinus) sont appris uniquement sur le **train propre**. Toute perte sur image corrompue reflète uniquement la dérive des features du backbone.
- **Corruptions au test et au train** : évaluation sur le test propre et les 19 corruptions × 5 sévérités de Hendrycks & Dietterich (2019) (15 du benchmark + 4 de validation) ; pour les runs à train corrompu, une fraction `p ∈ {0,25 ; 0,5 ; 1}` du train reçoit une corruption figée (`gaussian_noise`, `impulse_noise`, `fog` ou `contrast`, sévérités 1, 3, 5) tirée avec la même seed pour tous les modèles.
- **Métriques principales** : **précision brute** et **rétention** (`précision corrompue / précision propre` du même modèle), qui compare sur un pied d'égalité des méthodes partant de précisions propres différentes (`ssl_kit.metrics.robustness` calcule également les ratios `CE` et `Relative CE` lorsqu'on compare un modèle entraîné sur train corrompu à sa baseline saine).
- **Diagnostics géométriques** : invariance `cos(f(x), f(c(x)))` brute, normalisée par le plancher et centrée, CKA linéaire, RankMe, participation ratio, silhouette.


## Installation et tests

```bash
source scripts/env.sh                       # configure l'environnement et $HDDL_SCRATCH
uv sync                                     # installe les dépendances Python
bash scripts/py.sh scripts/prepare_data.py  # prépare Imagenette -> $HDDL_SCRATCH/data/imagenette/
```

Lancer la suite de tests :

```bash
bash scripts/py.sh -m pytest tests             # tests unitaires rapides (CPU)
bash scripts/py.sh -m pytest tests --runslow   # inclut les tests GPU / checkpoints
```


## Reproduire les expériences et l'oral

Régénérer toutes les figures des slides et exécuter les 157 vérifications numériques de l'oral depuis les JSON versionnés (CPU, quelques secondes) :

```bash
source scripts/env.sh && "$UV_PROJECT_ENVIRONMENT/bin/jupyter" nbconvert --to notebook --execute --inplace oral/oral.ipynb
```

Relancer les entraînements et évaluations sur GPU (tout run déjà terminé est automatiquement sauté ; `--reeval` recalcule uniquement l'évaluation) :

```bash
# Pistes 1 & 2 — Baselines propres (p = 0) et train corrompu fort (p = 1, sév. 5) des 3 méthodes
bash scripts/py.sh experiments/train_and_evaluate_on_corruptions/run.py --model mae ijepa lejepa --p 0 1 --severity 5

# Piste 1 — Grille complète en p ∈ {0 ; 0,25 ; 0,5 ; 1} et sévérités {1, 3, 5} pour un modèle donné
bash scripts/py.sh experiments/train_and_evaluate_on_corruptions/run.py --model mae

# Piste 2 — Les deux contrôles échangeant la cible (10 runs chacun)
bash scripts/py.sh experiments/train_and_evaluate_on_corruptions/run.py --model ijepa_pixels mae_latent

# Piste 3 — Poids λ de SIGReg et ablation du ColorJitter sous LeJEPA
bash scripts/py.sh experiments/sigreg_and_robustness/run.py --seed 0 1
bash scripts/py.sh experiments/color_jitter_and_robustness/run.py --seed 0 1

# Annexe — Vérification externe sur MAE et I-JEPA ViT-H/14 publics
bash scripts/py.sh annexes/exp_4_pretrained_vith/run.py

# Synthèse — Analyse d'invariance géométrique des embeddings (CPU)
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
