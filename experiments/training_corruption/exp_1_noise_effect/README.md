Expérience 1 :

Influence de données d'entraînement corrompues sur le backbone.

Idée:
Prendre les corruptions de https://arxiv.org/pdf/1903.12261
(Benchmarking Neural Network Robustness to Common Corruptions and Perturbations)

Entraîner un LeJEPA from scratch sur le dataset retenu par le pilote (cf PROTOCOLE.md), avec une fraction p des images d'entraînement corrompues par une seule corruption, à une sévérité donnée.
On corrompt le dataset de base une fois pour toutes, sans toucher à la pipeline d'entraînement (augmentations, loss).
C'est le même cadre que pour les attaques plus tard : l'attaquant modifie les données, pas l'entraînement.

Comparer ensuite (même backbone, mêmes seeds etc) les modèles pour différentes corruptions, sévérités et valeurs de p.

Logique :

for corruption in corruptions:
  for severity in severities:
    for p in ps:
      model.train(fraction p du train corrompue par corruption à severity)
      model.eval(test propre)


Hypothèse:

La loss de LeJEPA rend le modèle invariant à ce qui change entre les vues d'une même image.
Une corruption figée dans le dataset est présente dans toutes les vues de l'image, donc rien ne pousse le modèle à l'ignorer : il risque de l'encoder comme du signal.
C'est l'inverse du résultat de https://arxiv.org/pdf/2505.12477, où le bruit tiré à la volée dans l'augmentation améliore les représentations.

On s'attend donc à une dégradation quand p et la sévérité augmentent.
À regarder : est-ce que ça dépend de la famille de corruption ? (bruit haute fréquence vs brouillard / contraste, cf Yin et al. 2019, https://arxiv.org/abs/1906.08988)


Corruption du dataset:

- corruptions utilisées : 4 des 15 du benchmark de Hendrycks. Deux bruits (gaussian_noise, impulse_noise) et deux corruptions basse fréquence (fog, contrast)
- shot_noise écarté : bruit de Poisson, quasi identique à gaussian_noise à ces niveaux
- une seule corruption et une seule sévérité par run
- on tire une fraction p des images du train (seed fixée). Ce sont les mêmes images pour toutes les corruptions, sévérités et seeds d'entraînement, et le tirage est emboîté en p (les images corrompues à p = 0.25 le sont aussi à p = 0.5)
- le tirage vient d'une seed fixée : il se recalcule à l'identique (un test l'épingle), pas besoin de le sauvegarder
- les benchmarks corrompus (CIFAR-10-C, ImageNet-C...) ne couvrent que le test, donc on génère nous-mêmes le train corrompu avec le code du papier (make_cifar_c.py, make_tinyimagenet_c.py...)


Conditions:

- corruption dans {gaussian_noise, impulse_noise, fog, contrast}
- sévérité dans {1, 3, 5}
- p dans {0.25, 0.5, 1}
- p = 0 == la baseline (LeJEPA propre), commune à toutes les corruptions et sévérités
- mm backbone, mm hyperparamètres, mm augmentations pour tout le monde (cf PROTOCOLE.md)
- 2 seeds par condition, donc 4 x 3 x 3 x 2 = 72 runs, plus les 2 runs de la baseline (~12h)

Contrôle si on a le temps : mêmes corruptions, mais tirées à la volée dans l'augmentation au lieu d'être figées dans le dataset. Ça teste directement l'hypothèse.


Évaluation:

Tout passe par le protocole commun (PROTOCOLE.md), sur le test propre uniquement : on mesure ce que les données corrompues font au backbone, pas sa robustesse aux corruptions à l'inférence.
Ce qu'on regarde en priorité ici :

- accuracy propre (sonde linéaire, kNN) en fonction de p et de la sévérité, pour chaque corruption
- structure de l'espace latent : statistique SIGReg, rang effectif (RankMe, participation ratio), silhouette, CKA contre la baseline


Résultats attendus:

- courbes des métriques en fonction de p et de la sévérité, une par corruption
- réponse à : à partir de quel p et de quelle sévérité le backbone se dégrade, et est-ce que ça dépend de la corruption


Questions ouvertes:

- est-ce que les valeurs de p sont les bonnes ? à revoir après les premiers runs, on rajoutera peut-être des petites valeurs (0.01, 0.05) pour l'adversarial
