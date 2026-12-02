Expérience 3 :

L'expérience 1 refaite avec I-JEPA à la place de LeJEPA.


Question :

I-JEPA perd-il plus que LeJEPA quand une partie du train est corrompue ? Et devient-il plus robuste à la corruption qu'il a vue ?


Ce qui change par rapport à l'exp 1 : seulement le modèle.

- I-JEPA (Assran et al. 2023, https://arxiv.org/abs/2301.08243), code officiel de Meta copié dans `src/lejepa_kit/_ijepa/` (licence CC BY-NC 4.0)
- un encodeur de contexte et un prédicteur appris, un encodeur cible en moyenne mobile (EMA). La loss compare, dans l'espace latent, les blocs masqués prédits à ceux de l'encodeur cible. Pas de SIGReg, pas de vues multiples
- ViT-S/8 à 128 px : grille 16 x 16, celle d'ImageNet 224 px en patch 14, donc les échelles de masques officielles s'appliquent telles quelles
- recette officielle de Meta, sauf epochs et batch, pris à LeJEPA (200, 256) pour la comparaison ; lr mis à l'échelle du batch (1,25e-4)
- augmentation officielle : un recadrage aléatoire, rien d'autre
- on évalue l'encodeur cible, moyenne des tokens (papier, annexe A.1)

Ce qui ne change pas : Imagenette 128 px, les 4 corruptions, les sévérités, p, les seeds, le tirage des images corrompues (même `DRAW_SEED`), l'évaluation (`evaluate.py`).
En plus de l'exp 1 : chaque modèle est aussi évalué sur les 19 x 5 tests corrompus (CE, mCE, Relative mCE), et les features du test sont enregistrées toutes les 10 epochs pour voir l'espace latent évoluer.


Vérification contre le code officiel (`tests/test_ijepa.py`) : init, loss, schedules (lr, weight decay, EMA) et mise à jour EMA identiques à ceux de `train.py` et `helper.py` de Meta.
A/B de bout en bout contre la boucle officielle : pas encore fait.


Relancer :

```bash
bash scripts/py.sh experiments/training_corruption/exp_3_ijepa_noise_effect/run.py --p 0                      # baselines d'abord
bash scripts/py.sh experiments/training_corruption/exp_3_ijepa_noise_effect/run.py --p 1 0.5 0.25 --corruption fog
```

Un run fait environ 30 min sur une H100 (entraînement 25 min, éval sur les tests corrompus comprise), soit environ 9 h pour la grille sur 4 GPU.


Analyse : [resultats.ipynb](resultats.ipynb), à partir des JSON. Les GIF de l'espace latent (ACP et t-SNE) demandent les snapshots sur `$HDDL_RUNS`.
