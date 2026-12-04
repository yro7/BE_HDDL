Expérience 1 (test) : la baseline face aux images corrompues

Statut : les 5 seeds ont tourné (2 décembre, commit cdafcd2). Résultats et bilan dans `resultats.ipynb`.


Idée :

Entraîner la recette du pilote sans rien changer, sur le train propre, puis évaluer le backbone sur le test corrompu : les 19 corruptions de Hendrycks (15 du benchmark + 4 de validation) × 5 sévérités.
C'est la version « test » de training_corruption/exp_1_noise_effect : là-bas la corruption est dans le train et on teste sur du propre, ici le train est propre et la corruption est dans le test.

Cette expérience a deux rôles :
- décrire LeJEPA tel quel : à quelles corruptions il résiste, à partir de quelle sévérité il cède
- servir de référence à tout le dossier test_corruption : le CE se normalise par elle, et elle donne le bruit de mesure et la droite de robustesse effective


Logique :

for seed in seeds:
  model.train(train propre, seed)
  for checkpoint in (epoch 25, 50, 100, 200):
    model.eval(test propre + 19 corruptions × 5 sévérités)


Hypothèse :

LeJEPA apprend à ignorer ce qui change entre les vues d'une même image. Le backbone devrait donc résister aux corruptions que ses augmentations produisent déjà, dans la plage où elles les produisent, et céder au-delà :
- contraste : le color jitter multiplie le contraste par un facteur entre 0,2 et 1,8. La corruption contrast de Hendrycks le multiplie par 0,4, 0,3, 0,2, 0,1, 0,05 : on sort de la plage à partir de la sévérité 4
- flou : les augmentations floutent une vue sur deux, avec σ entre 0,1 et 2 à 128 px. gaussian_blur a σ = 1, 2, 3, 4, 6 à 160 px, soit environ 0,8, 1,6, 2,4, 3,2, 4,8 à 128 px : on sort de la plage à partir de la sévérité 3
- bruit : rien dans les augmentations n'y ressemble, donc ça doit coûter dès la sévérité 1

Les 2 baselines déjà évaluées sur le test corrompu (p0_s0 et p0_s1 de training_corruption/exp_1_noise_effect) vont dans ce sens : contrast 0,87 → 0,83 → 0,75 aux sévérités 1, 4, 5 ; gaussian_blur 0,87 → 0,79 → 0,60 → 0,17 aux sévérités 1, 3, 4, 5 ; gaussian_noise déjà 0,81 à la sévérité 1 (0,874 sur le propre).
L'hypothèse a donc été formulée après avoir vu ces chiffres. Les 5 seeds la confirment ou non, et le vrai test est d'ajouter une corruption aux vues (une expérience suivante du dossier).


Conditions :

- recette du pilote, inchangée (`Config()` par défaut : Imagenette 128 px, ResNet-18, 200 epochs, λ = 0.02), train propre
- 5 seeds (0 à 4), soit ~45 min d'entraînement plus les évaluations
- seeds 0 et 1 : même configuration que p0_s0 et p0_s1 de training_corruption/exp_1. Ça sert de contrôle de reproductibilité (pas au bit près : cudnn.benchmark, TF32)
- checkpoints évalués : epochs 25, 50, 100 et 200 (le modèle final)


Évaluation :

Protocole commun (README racine), `evaluate` sans `clean_only` : sonde linéaire et kNN entraînées sur le train propre, appliquées au test propre et aux 95 tests corrompus.
Ce qu'on regarde :

- accuracy par corruption et par sévérité (linéaire, kNN), regroupée par famille de Hendrycks : bruit, flou, météo, numérique, plus les 4 de validation à part
- la chute entre propre et corrompu, moyennée sur les 15 du benchmark
- invariance cos(f(x), f(c(x))) par corruption et sévérité. Sur les 2 baselines existantes, elle classe les 95 conditions comme la sonde (Spearman 0,99) : à revérifier sur 5 seeds. Plancher : cos entre images sans rapport (`invariance_floor`, ~0,36)
- bruit de mesure : CE de chaque seed rapporté aux autres, par corruption et en moyenne (mCE). C'est le seuil sous lequel la suite ne conclut pas
- robustesse effective : accuracy corrompue en fonction de l'accuracy propre, pour les 4 checkpoints × 5 seeds. La droite qui passe par ces points est ce qu'on gagne « gratuitement » en étant plus précis
- CKA entre seeds sur le test propre (`cka_vs_ref`, contre s0) : la référence pour lire les CKA des expériences suivantes


Résultats attendus :

- le profil de robustesse de la baseline : une figure accuracy × corruption × sévérité
- le seuil de bruit : l'écart de mCE (et de CE par corruption) en dessous duquel deux modèles ne se distinguent pas
- la droite de robustesse effective
- réponse à : la robustesse de la baseline suit-elle la plage couverte par ses augmentations ?


Questions ouvertes :

- 5 seeds suffisent-elles ? À revoir selon l'écart-type du CE après les runs
- p0_s0 et p0_s1 de training_corruption/exp_1 sont la même recette. On réentraîne pour que le dossier soit autonome ; s'ils diffèrent au-delà du bruit, il faudra comprendre pourquoi
- le Relative CE normalisé par la baseline explose quand le dénominateur est petit (brightness, saturate : la baseline n'y perd presque rien, cf EVALUATION.md 4.3). Toujours donner l'accuracy brute à côté
