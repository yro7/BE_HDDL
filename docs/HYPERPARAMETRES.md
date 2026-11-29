# Hyperparamètres de la baseline I-JEPA

Fichier de référence : `configs/baseline.yaml`. Ce document dit d'où vient chaque valeur.
Sources : **officiel** = config `in1k_vith14_ep300.yaml` du dépôt facebookresearch/ijepa (commit 52c1ae9) ;
**adapté** = valeur officielle modifiée pour CIFAR-10 ; **choix** = décidé par l'équipe, sans référence.

Important : le papier I-JEPA ne donne aucun réglage ni aucun résultat pour CIFAR-10. Toutes les valeurs « officiel » sont celles d'ImageNet à 224 px. Elles n'ont pas été réglées sur CIFAR-10.

## Données et augmentation

| Paramètre | Valeur | Source | Remarque |
|---|---|---|---|
| Dataset | CIFAR-10 (50 000 train, 10 000 test, 32x32) | choix | Rapide, permet des seeds. CIFAR-10-C existe pour le test. |
| Recadrage aléatoire | échelle 0.3 à 1.0, sortie 32 px | officiel (échelle) | |
| Flip horizontal, couleur, flou | désactivés | officiel | La config officielle les désactive. |
| Normalisation | moyenne et écart-type de CIFAR-10 | choix | Remplace celles d'ImageNet. |
| Batch | 512 | adapté | Officiel : 2048 (128 par GPU). |

## Modèle

| Paramètre | Valeur | Source | Remarque |
|---|---|---|---|
| Encodeur | ViT-small (384 dim, 12 couches, 6 têtes) | choix | Officiel : ViT-huge. ViT-small existe dans le code officiel. |
| Taille de patch | 2, sans agrandir les images | adapté | Officiel : 14. Grille 16x16 = 256 tokens, comme ImageNet 224 avec patch 14. Avec patch 4 (grille 8x8), `min_keep=10` fait boucler le collateur de masques. |
| Prédicteur | profondeur 6, largeur 384 | adapté | Officiel : profondeur 12, largeur 384. Réduit car l'encodeur est petit. |

## Masquage (I-JEPA)

| Paramètre | Valeur | Source | Remarque |
|---|---|---|---|
| Blocs cibles | 4 blocs, échelle 0.15 à 0.2, ratio 0.75 à 1.5 | officiel | Sur la grille 16x16 : 35 à 54 tokens par bloc (mesuré). |
| Bloc de contexte | 1 bloc, échelle 0.85 à 1.0 | officiel | 45 à 85 tokens de contexte par exemple après troncature au minimum du batch (mesuré). |
| min_keep, allow_overlap | 10, non | officiel | |

Avec patch 2 la grille est celle d'ImageNet (16x16), les échelles officielles s'appliquent telles quelles. Les échelles de masquage restent le premier candidat pour le facteur secondaire.

## Optimisation

| Paramètre | Valeur | Source | Remarque |
|---|---|---|---|
| Optimiseur | AdamW, pas de weight decay sur biais et paramètres 1-D | officiel | |
| Learning rate | 5e-5 vers 2.5e-4 (warmup), puis cosinus vers 1e-6 | adapté | Officiel : 2e-4 vers 1e-3 pour un batch de 2048. Mis à l'échelle du batch (512), choisi par criblage sur le hold-out du train (voir ci-dessous). |
| Warmup | 40 epochs | officiel | Sur 300 epochs. |
| Weight decay | 0.04 vers 0.4 (cosinus) | officiel | |
| EMA de l'encodeur cible | 0.996 vers 1.0 (linéaire) | officiel | |
| Epochs | 300 | officiel | Avec 97 pas par epoch, cela fait environ 29 000 pas. Le run officiel en fait environ 187 000. |
| Précision | bf16 | officiel | |
| Loss | smooth L1 entre prédiction et sortie normalisée (LayerNorm) de l'encodeur cible | officiel | |

## Suivi et évaluation

| Paramètre | Valeur | Source | Remarque |
|---|---|---|---|
| Suivi pendant l'entraînement | kNN tous les 10 epochs, banque de 45 000 images du train, 5 000 requêtes du train | choix | Le test n'est jamais utilisé pour le suivi ni pour régler quoi que ce soit. |
| kNN | k = 20, similarité cosinus, vote pondéré exp(sim / 0.07) | choix | Pondération courante dans les travaux sur les représentations auto-supervisées. |
| Sonde linéaire | AdamW lr 1e-3, weight decay 1e-4, 100 epochs, batch 1024, features standardisées | choix | Le papier utilise LARS, batch 16384, 50 epochs, et balaie 3 learning rates et 2 weight decays sur ImageNet. Nous fixons une recette unique, entraînée une fois sur le train propre. |
| Features évaluées | moyenne des tokens de patch de l'encodeur cible (et du contexte en suivi) | officiel | Papier I-JEPA, annexe A.1 : « We use the target-encoder for evaluation and average pool its output ». Pas de token CLS. |
| Seeds | 3 par configuration | choix | |

## Ce qui n'est pas validé

- Seul le learning rate a été réglé sur CIFAR-10, par un criblage de 60 à 70 epochs sur le kNN du hold-out du train (courbes dans results/screening/) : 1e-3 reste à kNN 0.32 à l'epoch 70, 5e-4 à 0.41 à l'epoch 60, 2.5e-4 atteint 0.52 à l'epoch 60 (RankMe 109). Le batch, la taille du prédicteur (6 couches ; 12 couches à lr 2.5e-4 est plus lent et en retard à l'epoch 40) et les échelles de masquage restent des points de départ.
- La baseline est jugée par son kNN sur le hold-out du train, comparé à un encodeur non entraîné (le plancher), et par la stabilité du RankMe. Aucun chiffre de référence de la littérature n'est utilisé.
- Si la baseline est faible, on règle avec le kNN du hold-out, jamais avec le test, puis on fixe les valeurs pour tous les runs.
