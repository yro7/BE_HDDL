Expérience 4 :

L'expérience 3 refaite avec un MAE à la place d'I-JEPA.


Question :

Prédire les pixels (MAE) au lieu de représentations (I-JEPA) change-t-il la robustesse quand une partie du train est corrompue ?
C'est le test de l'ingrédient de JEPA : on lui enlève la prédiction dans l'espace latent et on regarde ce qui reste.


Ce qui change par rapport à l'exp 3 : seulement le modèle.

- MAE (He et al. 2022, https://arxiv.org/abs/2111.06377), code officiel de Meta copié dans `src/ssl_kit/_mae/` (licence CC BY-NC 4.0)
- un encodeur qui ne voit que 25 % des patches, un décodeur qui reconstruit les pixels des patches masqués. Loss : erreur quadratique sur les patches masqués, pixels normalisés par patch
- même encodeur que I-JEPA : ViT-S/8 à 128 px, grille 16 x 16
- recette officielle de Meta, sauf epochs et batch, pris à LeJEPA et I-JEPA (200, 256) pour la comparaison ; lr de base 1,5e-4 mis à l'échelle du batch, warmup 10 epochs (même fraction que les 40 sur 800 du papier)
- augmentation officielle : recadrage aléatoire (échelle 0,2 à 1) et retournement horizontal
- on évalue la moyenne des tokens de l'encodeur sur l'image entière, sans masque, comme pour I-JEPA

Ce qui ne change pas : Imagenette 128 px, les 4 corruptions, les sévérités, p, les seeds, le tirage des images corrompues (même `DRAW_SEED`), l'évaluation (`evaluate.py`), y compris les 19 x 5 tests corrompus et les features du test enregistrées toutes les 10 epochs.


Vérification contre le code officiel (`tests/test_mae.py`) : construction, loss à masque donné, schedule du lr, groupes de weight decay identiques à ceux de `models_mae.py`, `lr_sched.py` et `main_pretrain.py`.
Écarts avec la boucle officielle : bfloat16 au lieu de fp16 avec loss scaler, pas d'entraînement distribué.
Modèle contre le code officiel exécuté avec timm 0.3.2 (la version imposée par Meta), mêmes poids : init identique bit à bit, loss à 2e-7, gradients à 1e-6 en relatif.
A/B de la boucle d'entraînement contre la boucle officielle (fp16, GradScaler, `lr_sched.py` et `add_weight_decay` de Meta), mêmes batches et mêmes masques, 40 epochs : écart de loss d'au plus 1,6e-3, loss finale identique, schedule du lr identique. Pas fait à 200 epochs.
Les 74 runs de la grille sont faits. Sept runs à p = 0,25 (fog et contrast, sévérités 3 et 5) ont été entraînés deux fois en parallèle par erreur de lancement : leurs `log.jsonl` sont abîmés, leurs résultats sont cohérents avec leurs voisins.


Relancer :

```bash
bash scripts/py.sh experiments/exp_4_mae_corrupted_train/run.py --p 0                                  # baselines d'abord
bash scripts/py.sh experiments/exp_4_mae_corrupted_train/run.py --p 1 --severity 5                      # le minimum pour la comparaison avec LeJEPA
bash scripts/py.sh experiments/exp_4_mae_corrupted_train/run.py                                        # toute la grille
```

Les options `--corruption`, `--severity`, `--seed` restreignent la grille. Le minimum pour l'histoire (baseline et 4 corruptions à p = 1, sévérité 5, 2 seeds) fait 10 runs.

Analyse par corruption (section 3 ter de `resultats.ipynb`) : `spectre_corruptions.py` mesure le contenu fréquentiel de chacune des 19 x 5 corruptions du test (sur 512 images, CPU, quelques minutes) et l'écrit dans `results/spectre_corruptions.json`.

```bash
bash scripts/py.sh experiments/exp_4_mae_corrupted_train/spectre_corruptions.py
```
