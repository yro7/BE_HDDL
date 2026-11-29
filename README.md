# Qu'est-ce qui rend un réseau de neurones robuste aux images corrompues ?

Projet High-Dimensional Data & Deep Learning, sujet IMG1. Nous étudions le modèle **I-JEPA** (code officiel de Meta) sur **CIFAR-10**.

## L'idée en cinq étapes

1. **On entraîne I-JEPA sur un dataset sain.** I-JEPA apprend à représenter les images sans étiquettes : il n'a pas de décodeur de pixels, il apprend un *espace latent* (un vecteur par image).
2. **On pose une petite tête sur cet encodeur gelé pour une tâche précise.** Ici : classer les 10 classes de CIFAR-10 (une couche linéaire, et un kNN).
3. **On refait la même chose sur des datasets bruités.** Chaque type de bruit (bruit gaussien, flou, brouillard, etc., ceux du papier CIFAR-10-C) donne un nouveau modèle : même architecture, mêmes hyperparamètres, même tête. **Seul le dataset d'entraînement change.**
4. **On compare les modèles** sur des images propres et sur des images corrompues : lequel reste le meilleur quand les images sont abîmées ?
5. **On cherche pourquoi (« what makes »).** Si s'entraîner sur du bruit rend plus robuste, on regarde quels ingrédients en sont la cause : hyperparamètres (masquage, durée d'entraînement…), forme de l'espace latent, littérature.

## Ce qu'on mesure

- **Accuracy** de la tête sur le test propre et sur CIFAR-10-C (19 corruptions, 5 sévérités chacune).
- **CE / mCE** (Corruption Error) du papier de Hendrycks & Dietterich : l'erreur sous corruption, rapportée à celle de notre modèle entraîné sur images propres (100 = autant que lui, moins de 100 = plus robuste).
- **RankMe** (Garrido et al., ICML 2023, arXiv:2210.02885) : rang effectif des features, c'est-à-dire combien de directions l'espace latent utilise vraiment. Il se calcule sans étiquettes ; proche de 1, l'encodeur s'est effondré. Nous l'utilisons comme alarme d'effondrement.
- Le bruit gaussien est la corruption que nous *voyons* à l'entraînement ; toutes les autres sont *non vues* et rapportées séparément.

Les définitions précises sont dans `docs/DEFINITIONS.md`.

## Où on en est

- Baseline propre : I-JEPA ViT-small, 300 epochs, 3 seeds (accuracy linéaire 70,9 %).
- Premier modèle entraîné sur bruit gaussien (sévérité 5) : 65,6 % sur le test propre, mais 49,7 % sous bruit gaussien de sévérité 5, contre 17,1 % pour le modèle propre. Il est en revanche moins robuste au flou, au brouillard et au contraste. **Ce résultat repose pour l'instant sur une seule seed.**
- Tour de 100 epochs (environ 1 h chacun, 1 seed), un modèle par corruption de sévérité 5, comparé à un modèle propre de même durée : le bruit gaussien est le seul à changer nettement le profil de robustesse (CE 90 sur les bruits contre 105 à 111 sur le reste) ; le flou et le brouillard ne se distinguent pas du modèle propre avec une seule seed. L'évolution de l'espace latent (ACP) est dans `results/figures/*.gif`.
- Ensuite : les autres corruptions et plus de seeds, puis le « what makes ».

Le détail des étapes, des courbes et des choix est dans `docs/etat_des_lieux/etat_des_lieux.pdf`.

## Contenu du dépôt

| Chemin | Rôle |
|---|---|
| `src/ijepa_kit/` | Code : I-JEPA sous PyTorch Lightning (`vendor/` = code officiel de Meta), corruptions, évaluation, métriques |
| `configs/` | Configurations des entraînements (baseline, bruité, réglage du learning rate) |
| `scripts/` | Entraînement, évaluation, génération des jeux bruités, tableaux et figures |
| `docs/` | Définitions, hyperparamètres et leur source, rapport d'état des lieux |
| `results/` | Résultats de robustesse et courbes de réglage |

## Reproduire

```bash
bash scripts/py.sh scripts/make_noisy_train.py --corruption gaussian_noise --severity 5   # jeu d'entraînement bruité
bash scripts/py.sh scripts/train.py --config configs/baseline.yaml --seed 0               # entraînement
bash scripts/py.sh scripts/eval_ckpt.py <run> --cifar10c <dossier CIFAR-10-C>             # évaluation
```

Les entraînements se lancent sur machine GPU ; le chemin de stockage se règle dans `scripts/env.local.sh` (non versionné).

## Références

- Assran et al., *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture* (I-JEPA), 2023, arXiv:2301.08243.
- Garrido, Balestriero, Najman & LeCun, *RankMe: Assessing the Downstream Performance of Pretrained Self-Supervised Representations by Their Rank*, ICML 2023, arXiv:2210.02885.
- Hendrycks & Dietterich, *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations*, ICLR 2019, arXiv:1903.12261.

Le code de Meta (`src/ijepa_kit/vendor/`) est sous licence CC BY-NC 4.0.
