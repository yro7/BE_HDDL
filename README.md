# Prédire les pixels ou les embeddings ? De MAE à LeJEPA, ce qui rend l'auto-supervisé robuste aux images corrompues

Projet IMG1, « What makes a neural network robust to corrupted images? ». Groupe : Marin, Matthias, Mehdi.

[![Démo sur Hugging Face Spaces](https://img.shields.io/badge/Hugging%20Face-Spaces-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/spaces/Ykuzaa/ssl-robustesse-corruptions)


## La question

Hypothèse : un modèle auto-supervisé dont la loss se calcule dans l'espace latent (il prédit des embeddings) a des features plus robustes aux images corrompues qu'un modèle qui prédit des pixels.

Pourquoi on s'y attend :
- reconstruire des pixels pousse l'encodeur à garder ce qui porte de la variance dans l'image, bruit compris, même quand ça ne sert pas à reconnaître l'objet ([Balestriero & LeCun 2024](https://arxiv.org/abs/2402.11337))
- une cible latente favorise les features qui aident à prédire, et laisse de côté les features bruitées ([Littwin et al. 2024](https://arxiv.org/abs/2407.03475), sur des réseaux linéaires profonds)
- quand les features inutiles ont une grande amplitude, comme du bruit, prédire dans l'espace latent demande une condition plus faible que reconstruire ([Van Assel et al. 2025](https://arxiv.org/abs/2505.12477), en forme close)

On compare trois méthodes, de la plus « pixels » à la plus « latente », sur les mêmes images et avec la même évaluation :

| | MAE | I-JEPA | LeJEPA |
|---|---|---|---|
| la loss compare | les pixels des patches masqués | les embeddings des blocs masqués (encodeur cible en moyenne mobile) | les embeddings de plusieurs vues d'une image, plus SIGReg |
| encodeur | ViT-S/8 | ViT-S/8 | ResNet-18 |
| augmentations | recadrage (0,2 à 1), retournement | recadrage (0,3 à 1) | recadrage, couleur, gris, flou, solarisation, retournement |
| code | officiel (Meta) | officiel (Meta) | exemple officiel, repris dans le kit |
| précision propre (sonde linéaire) | 64,6 % | 70,6 % | 87,4 % |
| expérience | exp 1, `--model mae` | exp 1, `--model ijepa` | exp 1, `--model lejepa` ; exp 2 (poids de SIGReg) |

Du MAE à I-JEPA, c'est surtout la cible qui change (pixels puis embeddings). D'I-JEPA à LeJEPA, la cible reste latente, mais les augmentations, le régulariseur et l'encodeur changent.

Cadre commun : Imagenette (10 classes d'ImageNet) en 128 px, 200 epochs, batch 256, 2 seeds.
Deux façons d'abîmer les images :
- **au test** : le modèle est entraîné sur des images propres, puis évalué sur les 19 corruptions de Hendrycks & Dietterich (2019) à 5 sévérités
- **à l'entraînement** : une fraction p du train est corrompue (gaussian_noise, impulse_noise, fog, contrast ; sévérités 1, 3, 5 ; p ∈ {0,25 ; 0,5 ; 1}), toujours les mêmes images pour les trois méthodes. Le modèle est ensuite évalué sur le test propre et sur le test corrompu


## Ce qu'on a trouvé

Les chiffres viennent de [exp_1_corrupted_train/resultats_mae.ipynb](experiments/exp_1_corrupted_train/resultats_mae.ipynb), qui compare les trois méthodes.

![MAE, I-JEPA et LeJEPA face aux 4 corruptions de la grille](experiments/exp_1_corrupted_train/results/figures/mae/fig4_mae_ijepa_lejepa_sain_bruite.png)

*Précision de la sonde linéaire en fonction de la sévérité du test (0 = test propre). Pointillés : modèle entraîné sur images propres. Traits pleins : modèle entraîné sur la corruption du test (p = 1, sévérité 5). En bas : la même chose en % de la précision propre du modèle sain de la même méthode. Moyenne de 2 seeds.*

1. **Modèle entraîné sur des images propres, testé sur des images corrompues.** En moyenne sur les 15 corruptions du benchmark et les 5 sévérités, le MAE garde 61 % de sa précision propre, I-JEPA 73 %, LeJEPA 78 %. L'écart entre MAE et I-JEPA vient des bruits et des flous : au bruit gaussien de sévérité 5, le MAE garde 27 % de sa précision, I-JEPA 40 %. Sur fog, brightness, frost et saturate, le MAE fait aussi bien ou mieux qu'I-JEPA.
2. **Modèle entraîné sur du bruit, testé sur ce bruit.** Au bruit gaussien de sévérité 5, I-JEPA passe de 28 % (modèle propre) à 57 %, LeJEPA de 32 % à 76 %. Le MAE ne bouge pas (de 17 % à 18 %). I-JEPA et LeJEPA apprennent à ignorer le bruit vu à l'entraînement, le MAE non ; le contrôle ci-dessous montre que ce n'est pas la cible en pixels à elle seule.
3. **Modèle entraîné sur du fog, testé sur du fog.** Seul LeJEPA en profite (68 % contre 46 % pour son modèle propre, au fog de sévérité 5). I-JEPA (23 %) et le MAE (20 %) ne gagnent rien. Ce n'est donc pas la cible latente qui joue ici, mais ce qui sépare LeJEPA d'I-JEPA : ses vues et ses augmentations.
4. **Sur le test propre, un train bruité coûte à peu près autant aux trois méthodes** (6 à 8 points à p = 1, sévérité 5). Sur fog et contrast, c'est le MAE qui perd le moins (fog de sévérité 5 : 3 points, contre 14 pour I-JEPA et 8 pour LeJEPA).

### Le contrôle : la cible ou la recette ?

Entre le MAE et I-JEPA, la cible change, mais la recette aussi (masquage, décodeur, encodeur évalué). Deux paires minimales les séparent : dans chaque recette, on ne change que la cible, à code et poids initiaux égaux. Ce sont deux modèles de plus de l'[exp 1](experiments/exp_1_corrupted_train), entraînés sur la grille de la figure principale.

|  | cible en pixels | cible latente |
|---|---|---|
| recette du MAE | MAE (`--model mae`) | MAE latent (`--model mae_latent`) |
| recette d'I-JEPA | I-JEPA pixels (`--model ijepa_pixels`) | I-JEPA (`--model ijepa`) |

![L'effet de la cible sur la rétention, corruption par corruption, dans les deux recettes](experiments/exp_1_corrupted_train/results/figures/mae_latent/fig_cible_deux_recettes.png)

*Effet de la cible latente (latent − pixels) sur la rétention de chaque corruption du test, en fonction de sa fréquence. Modèles entraînés sur images propres, moyenne de 2 seeds.*

5. **Au test, la cible a le même effet dans les deux recettes.** La cible latente gagne 6 à 12 points de rétention sur les bruits et en perd 4 à 14 sur les corruptions photométriques (givre, fog, luminosité). L'effet croît avec la fréquence de la corruption (Spearman ρ = +0,66 dans la recette du MAE, +0,83 dans celle d'I-JEPA), et les deux effets se ressemblent corruption par corruption (ρ = +0,47). En moyenne il est petit (+2,5 et +0,8 points) : gains et pertes se compensent. L'écart moyen entre le MAE et I-JEPA vient de la recette : I-JEPA pixels retient autant qu'I-JEPA (73,2 contre 73,4 %), et c'est la recette qui fait l'écart sur les flous.
6. **À l'entraînement, la cible et la recette interagissent.** Entraînés sur du bruit gaussien, trois modèles sur quatre gagnent 27 à 29 points sur ce bruit (sévérité 5). Seul le MAE, cible en pixels et recette du MAE, ne gagne rien : changer la cible (MAE latent : +29) ou la recette (I-JEPA pixels : +27) suffit. C'est propre à la sévérité 5 du bruit gaussien : en moyenne sur les sévérités, le MAE gagne aussi 13,5 points, et sur le bruit impulsionnel il gagne plus que le MAE latent (+17,8 contre +12,4).
7. **Vérification externe sur des modèles publics** ([exp 4](annexes/exp_4_pretrained_vith)). Les MAE et I-JEPA ViT-H/14 pré-entraînés sur ImageNet, passés dans la même évaluation : le MAE garde 49 % de sa précision sous bruit (I-JEPA : 69 %), comme notre petit MAE, malgré 94 % de précision propre. Mais en ViT-H, I-JEPA gagne aussi sur les corruptions photométriques. Ce n'est pas une paire minimale.

8. **Le poids de SIGReg n'explique pas la robustesse de LeJEPA** ([exp 2](experiments/exp_2_lejepa_lambda)). Entraîné avec λ = 0,005, 0,02 ou 0,08, LeJEPA change de géométrie (de 8 à 20 directions effectives), mais sa rétention bouge de 8 points au plus, contre 7 entre deux seeds. Sur un backdoor, en revanche, λ compte : l'attaque réussit 5 fois moins à λ = 0,08 qu'à 0,005 ([exp 5](annexes/exp_5_backdoor_lambda), 1 seed).

9. **Un modèle robuste garde l'image corrompue près de sa version propre** ([exp 3](experiments/exp_3_invariance), rien d'entraîné). On compare l'embedding d'une image propre et celui de la même image corrompue. Brut, le cosinus ne compare pas les modèles : tous les embeddings partagent une direction, et deux images sans rapport ont déjà un cosinus de 0,36 (LeJEPA) à 0,80 (MAE). Une fois ce plancher retiré, le classement des 5 modèles par cosinus suit celui par rétention dans 99 % des 95 cas (19 corruptions × 5 sévérités ; Spearman moyen +0,75, contre +0,27 brut). Au bruit gaussien de sévérité 5, l'image bruitée est, chez le MAE, plus loin de sa version propre que deux images sans rapport. Entraîner sur un bruit rend les 5 modèles invariants à ce bruit, mais pas au brouillard ni au contraste.

Réponse : ni la cible seule, ni la recette seule. Au test, prédire des embeddings protège des corruptions de haute fréquence (les bruits) et expose aux changements photométriques, quelle que soit la recette. À l'entraînement, la recette d'I-JEPA apprend à ignorer le bruit avec n'importe quelle cible ; dans celle du MAE, la cible latente débloque le bruit gaussien. Pour les corruptions globales (fog, contraste), c'est LeJEPA qui fait la différence, et pas par le poids de SIGReg : restent ses vues augmentées et son backbone, non isolés.

Limites :
- les paires minimales sont à notre échelle (ViT-S, Imagenette) ; en ViT-H, une seule paire publique, qui n'est pas minimale
- le blocage du MAE sur le bruit gaussien ne se retrouve pas sur le bruit impulsionnel, et on n'a pas testé son mécanisme (encodeur évalué, masquage)
- LeJEPA est un ResNet-18 et part 17 points au-dessus d'I-JEPA ; on compare les méthodes par la part de précision qu'elles gardent, ce qui ne corrige pas tout
- features gelées et sonde linéaire seulement. Le MAE est fait pour être fine-tuné, et son papier rapporte une bonne robustesse après fine-tuning
- 2 seeds, un seul dataset, 200 epochs


## Protocole d'évaluation

Le même pour toutes les expériences, dans `ssl_kit.evaluate` :
- le backbone est gelé. La sonde linéaire (LayerNorm + linéaire) et le kNN (k = 20, cosinus) sont entraînés sur le train **propre**, avec la même recette pour tous les modèles. Ils ne voient jamais d'image corrompue : si la précision baisse sur une image corrompue, c'est que le backbone l'a envoyée ailleurs dans l'espace latent
- test propre, puis 19 corruptions × 5 sévérités. Les 15 du benchmark sont moyennées, les 4 de validation (speckle_noise, gaussian_blur, spatter, saturate) sont données à part
- métrique principale : précision propre et Relative mCE. Avec E = 1 − précision de la sonde linéaire, et la référence = le modèle de la même méthode et de la même seed entraîné sur le train propre :
  - CE(c) = Σ_s E(modèle, c, s) / Σ_s E(réf, c, s) × 100
  - Relative CE(c) = Σ_s [E(modèle, c, s) − E(modèle, propre)] / Σ_s [E(réf, c, s) − E(réf, propre)] × 100
  - mCE et Relative mCE : moyennes sur les 15 corruptions du benchmark
- entre méthodes, qui ne partent pas du même niveau : la rétention, précision corrompue / précision propre du même modèle
- pour expliquer : invariance cos(f(x), f(c(x))), CKA, RankMe, participation ratio, silhouette

Règles fixées avant de regarder : une seule chose change à la fois ; des courbes sur les 5 sévérités, pas un seul point ; « plus robuste » seulement si l'écart dépasse le bruit entre seeds ; toujours la précision brute à côté des ratios (le Relative CE explose quand la référence ne perd presque rien, comme sur brightness).


## Organisation du dépôt

```
oral/oral.ipynb                      l'oral, slide par slide : chaque figure et chaque chiffre, refaits depuis les résultats
src/ssl_kit/                         le code commun : données, corruptions, entraînement des 3 méthodes, évaluation, métriques
experiments/                         les expériences du corps de l'oral
  exp_1_corrupted_train/             une fraction p du train corrompue : MAE, I-JEPA, LeJEPA et les deux contrôles de cible,
                                     un seul run.py (--model) ; un notebook par modèle, celui du MAE compare les trois méthodes
  exp_2_lejepa_lambda/               LeJEPA, poids λ de SIGReg
  exp_3_invariance/                  l'embedding d'une image propre contre celui de la même image corrompue
                                     (rien d'entraîné : relit les exp 1 et 2)
annexes/                             les expériences des annexes de l'oral
  exp_4_pretrained_vith/             vérification externe : MAE et I-JEPA ViT-H publics, même évaluation
  exp_5_backdoor_lambda/             un backdoor sous LeJEPA selon λ (code de la branche archive)
demo/                                la démo en ligne (Hugging Face Spaces)
scripts/                             env.sh (chemins), py.sh (lance un script avec le bon environnement), prepare_data.py,
                                     run_and_push.sh (lance une exp en arrière-plan et pousse ses résultats dans git)
tests/                               tests unitaires du kit (pytest)
rapport/                             rapport LaTeX
BIBLIOGRAPHY.md                      les papiers des trois méthodes et du benchmark de corruptions
```

Ordre de lecture : ce README, puis [oral/oral.ipynb](oral/oral.ipynb) (l'oral et ses sources), puis [exp_1_corrupted_train/resultats_mae.ipynb](experiments/exp_1_corrupted_train/resultats_mae.ipynb) pour la comparaison détaillée des trois méthodes, puis le détail de chaque méthode (`resultats_ijepa.ipynb`, `resultats_lejepa.ipynb`).
Le dépôt ne garde que les expériences que l'oral utilise, et le notebook de l'oral le vérifie : chaque dossier `experiments/exp_*` sert au corps de l'oral, chaque dossier `annexes/exp_*` à une annexe.
Avant le 2026-12-06, les cinq modèles de l'exp 1 étaient cinq expériences (exp 1, 3, 4, 5, 6 : `lejepa`, `ijepa`, `mae`, `ijepa_pixels`, `mae_latent`), et les exp 2, 4, 5 s'appelaient exp 8, 7, 9 (puis exp 2, 3, 4, jusqu'à l'ajout de l'exp 3 le même jour). Les JSON de résultats gardent leurs commits et leurs chemins d'origine.

Chaque expérience a un README (question, protocole, résultats, commandes), un `run.py` court qui ne fait qu'appeler le kit et un dossier `results/` commité ; l'exp 1 a aussi un notebook `resultats_<modèle>.ipynb` par modèle, qui ne lit que les JSON. Exception : l'exp 5 garde le code de la branche `archive`, qui ne tourne pas depuis main (voir son README).
Les checkpoints et les caches vont sur `$HDDL_SCRATCH` (`/scratch/hddl` si le dossier existe, `.scratch/` sinon), jamais dans git.
Le travail écarté en cours de route (pilote, backdoors, CTRL, LeJEPA sur 5 seeds) est sur la branche `archive` ou dans l'historique de main.


## Installation

```bash
source scripts/env.sh                       # chemins : venv, caches, checkpoints sur $HDDL_SCRATCH
uv sync                                     # torch cu128, timm, scikit-learn, imagecorruptions...
bash scripts/py.sh scripts/prepare_data.py  # Imagenette 160 px -> $HDDL_SCRATCH/data/imagenette/{train,test}_{x,y}.npy
```

Tests :

```bash
bash scripts/py.sh -m pytest tests             # rapides
bash scripts/py.sh -m pytest tests --runslow   # + ceux qui demandent le GPU ou un checkpoint LeJEPA entraîné
```


## Reproduire le résultat principal

La figure ci-dessus demande, pour chaque méthode, les modèles entraînés sur images propres et sur les 4 corruptions à p = 1, sévérité 5, avec 2 seeds : 10 runs par méthode.

```bash
bash scripts/py.sh experiments/exp_1_corrupted_train/run.py --model mae ijepa lejepa --p 0 1 --severity 5
```

Puis [exp_1_corrupted_train/resultats_mae.ipynb](experiments/exp_1_corrupted_train/resultats_mae.ipynb) refait la figure et les chiffres à partir des JSON. Ses sections sur p = 0,25 et 0,5 demandent la grille complète.

Le contrôle (10 runs chacun, la baseline et les 4 corruptions à p = 1, sévérité 5, 2 seeds), le poids de SIGReg, puis la vérification externe et l'invariance (rien à entraîner) :

```bash
bash scripts/py.sh experiments/exp_1_corrupted_train/run.py --model ijepa_pixels mae_latent   # I-JEPA cible en pixels, MAE cible latente
bash scripts/py.sh experiments/exp_2_lejepa_lambda/run.py --seed 0 1                          # LeJEPA, λ = 0,005 et 0,08
bash scripts/py.sh annexes/exp_4_pretrained_vith/run.py                                       # ViT-H publics
bash scripts/py.sh experiments/exp_3_invariance/run.py                                        # invariance, CPU
```

`resultats_ijepa_pixels.ipynb` et `resultats_mae_latent.ipynb` refont les figures du contrôle à partir des JSON ; le second lit les deux paires.

Enfin, l'oral (sans GPU, quelques secondes) : il refait les figures des slides dans `oral/figures/` et vérifie chaque chiffre écrit sur les slides.

```bash
source scripts/env.sh && $UV_PROJECT_ENVIRONMENT/bin/jupyter nbconvert --to notebook --execute --inplace oral/oral.ipynb
```

Un run déjà terminé est sauté. Le `run.py` de l'exp 1 demande `--model` ; sans autre option, il lance toute la grille du modèle (les 2 baselines d'abord, puis 72 runs, ou 8 pour les contrôles) ; `--p`, `--corruption`, `--severity`, `--seed` la restreignent, `--reeval` refait les évaluations sans réentraîner.
Ordre de grandeur : 10 min par run LeJEPA sur une L40S, 30 min par run I-JEPA sur une H100 (évaluation sur les 95 tests corrompus comprise).
Sur plusieurs machines : chacune lance sa part sur sa branche avec `bash scripts/run_and_push.sh experiments/<exp>/run.py [options]`. Les résultats arrivent dans git après chaque run, les checkpoints restent sur la machine.


## Architecture de `ssl_kit`

Les trois méthodes partagent le même contrat : un module avec `Config` et `pretrain(cfg, ds, run)`, un modèle avec `features(x) -> (feat, emb)` (on évalue `feat`), et des checkpoints `{"config", "net"}` que `models.load` sait relire. Tout le reste est commun : mêmes images corrompues, même extraction des features, mêmes sondes, mêmes métriques.

```
données ──► corrupt ──► pretrain / ijepa / mae ──► checkpoint
                                                       │
                                                   features (cache)
                                                       │
                     evaluate ──► metrics/probes, metrics/geometry ──► <run>.eval.json
                                  metrics/robustness (CE, mCE)  ◄── notebooks
```

| Module | Rôle |
|---|---|
| `data.py` | charge un dataset `.npy` entier sur le GPU ; sous-ensembles à seed fixe (toujours les mêmes images pour les figures) |
| `corrupt.py` | les 19 corruptions de Hendrycks & Dietterich, sévérités 1 à 5. Tire la fraction p du train à corrompre (emboîtée en p, la même pour toutes les méthodes), construit les tests corrompus. Copie patchée d'`imagecorruptions` dans `_imagecorruptions/` (numpy 2) |
| `augment.py` | augmentations LeJEPA calculées en batch sur GPU |
| `models.py` | encodeur LeJEPA (ResNet torchvision ou ViT timm + projecteur), `save` / `load` des checkpoints des trois méthodes ; `Adapter` pour évaluer un ViT public pré-entraîné avec le même protocole |
| `loss.py`, `pretrain.py` | LeJEPA : invariance entre vues + SIGReg (reprise de l'exemple officiel), boucle d'entraînement |
| `ijepa.py` | I-JEPA, code officiel de Meta dans `_ijepa/` (licence CC BY-NC 4.0) ; option `target="pixels"` (le contrôle `ijepa_pixels` de l'exp 1) |
| `mae.py` | MAE, code officiel de Meta dans `_mae/` (licence CC BY-NC 4.0) ; option `target="latent"` (le contrôle `mae_latent` de l'exp 1) |
| `features.py` | extraction des features d'un backbone gelé, cache disque invalidé si le checkpoint change ; lecture du cache seul, sans extraire |
| `evaluate.py` | le protocole ci-dessus : sondes sur le train propre, test propre et 19 × 5 tests corrompus |
| `metrics/probes.py` | sonde linéaire et kNN ; leur recette est écrite dans chaque JSON |
| `metrics/geometry.py` | RankMe, participation ratio, statistique SIGReg, invariance (brute et centrée), image retrouvée, centre de classe le plus proche, CKA linéaire, silhouette |
| `invariance.py` | l'exp 3 : invariance brute, normalisée par son plancher et centrée, depuis les `eval.json` et le cache de features ; ACP des centres de classe |
| `metrics/robustness.py` | CE, Relative CE, mCE, Relative mCE |
| `metrics/spectrum.py` | contenu fréquentiel d'une corruption : fréquence moyenne de la perturbation, part de haute fréquence |
| `viz.py`, `attention.py` | t-SNE du test ; cartes d'attention du token CLS (ViT) |
| `runs.py` | où un run écrit (`Run`), commit git dans chaque JSON, file de runs qui saute ceux déjà faits (`Queue`) |
