Expérience 1 :

Influence de données d'entraînement corrompues sur le backbone (I-JEPA).

Idée:
Prendre les corruptions de https://arxiv.org/pdf/1903.12261
(Benchmarking Neural Network Robustness to Common Corruptions and Perturbations)

Entraîner un I-JEPA (code officiel de Meta, pilotage Lightning) from scratch sur le dataset retenu (cf docs/DECISIONS.md), avec une fraction p des images d'entraînement corrompues.
On corrompt le dataset de base une fois pour toutes, sans toucher à la pipeline d'entraînement (augmentations, masquage, loss).
C'est le même cadre que pour les attaques plus tard : l'attaquant modifie les données, pas l'entraînement.

Comparer ensuite (même backbone, mêmes seeds etc) les modèles pour différentes valeurs de p.

Étape 1 (test d'existence) : I-JEPA propre (p = 0) contre I-JEPA bruité gaussien sur tout le train (p = 1).
Si I-JEPA est déjà robuste, on le dit et on regarde pourquoi. Sinon on étudie les hyperparamètres et la littérature (cf ROADMAP.md, partie 3).
Noter que le papier de Hendrycks décourage l'entraînement sur ses corruptions (il veut un test hors distribution) :
on le fait volontairement ici, c'est le sujet de l'expérience, et on le dit dans le résumé.


Hypothèse (à tester, pas acquise):

I-JEPA prédit, à partir d'un bloc de contexte, la représentation de blocs masqués de la même image.
Un bruit gaussien indépendant d'un pixel à l'autre n'est pas prédictible depuis le contexte : la loss pousse donc plutôt à l'ignorer.
Une corruption lisse et prédictible (brouillard, contraste) est au contraire présente dans tous les blocs, donc l'encodeur peut l'encoder comme du signal.
On s'attend donc à une dépendance à la famille de corruption (bruit haute fréquence vs brouillard / contraste, cf Yin et al. 2019, https://arxiv.org/abs/1906.08988).
Si le bruit est figé dans le dataset, il est identique à chaque epoch ; le tirer à la volée (contrôle ci-dessous) change ce que voit le modèle.
Référence à relire : https://arxiv.org/pdf/2505.12477 (bruit tiré à la volée dans l'augmentation).


Corruption du dataset:

- corruption principale : bruit gaussien, `x' = clip(x + sigma * N(0, I), 0, 1)` sur les pixels dans [0, 1], mêmes sigma que CIFAR-10-C (cf docs/DEFINITIONS.md)
- extension (design d'origine) : une corruption au hasard parmi les 15 du benchmark de Hendrycks (bruit, flou, météo, numérique) et une sévérité au hasard entre 1 et 5, sur une fraction p des images
- corruptions non vues : les 4 corruptions de validation du papier (speckle noise, gaussian blur, spatter, saturate), jamais utilisées à l'entraînement
- le tirage (quelles images, quelle corruption, quelle sévérité, quelle seed de bruit) est fait une seule fois et sauvegardé
- les benchmarks corrompus (CIFAR-10-C, ImageNet-C...) ne couvrent que le test, donc on génère nous-mêmes le train corrompu avec le code du papier (make_cifar_c.py, make_tinyimagenet_c.py...)


Conditions:

- p dans {0, 1} pour l'étape 1 ; puis {0, 0.1, 0.25, 0.5, 1} si on continue
- p = 0 == la baseline (I-JEPA propre)
- mm backbone, mm hyperparamètres, mm augmentations pour tout le monde (cf docs/DEFINITIONS.md)
- 3 seeds par valeur de p

Contrôle si on a le temps : même corruption, mais tirée à la volée dans l'augmentation au lieu d'être figée dans le dataset. Ça teste directement l'hypothèse.


Évaluation:

Tout passe par le protocole commun (docs/DEFINITIONS.md). Ce qu'on regarde en priorité ici :

- accuracy propre, mCE et Relative mCE en fonction de p, en séparant corruptions vues et non vues
- structure de l'espace latent en fonction de p : rang effectif (RankMe), invariance entre f(x) et f(corruption(x)), sonde « propre ou bruité »
- t-SNE : p = 0 vs p = 1, sur le test propre et sur le test corrompu


Résultats attendus:

- courbes des métriques en fonction de p
- figure t-SNE 2x2 (p = 0 / p = 1, test propre / test corrompu)
- réponse à : à partir de quel p le backbone se dégrade, et sur quelles corruptions


Questions ouvertes:

- dataset et taille de patch (CIFAR-10 demande de réadapter le masquage d'I-JEPA, cf docs/DECISIONS.md)
- tirage au hasard parmi les 15 corruptions, ou une seule corruption par run ? (une seule c'est plus lisible, mais beaucoup plus de runs)
- est-ce que les valeurs de p sont les bonnes ? à revoir après les premiers runs, on rajoutera peut-être des petites valeurs (0.01, 0.05) pour l'adversarial
