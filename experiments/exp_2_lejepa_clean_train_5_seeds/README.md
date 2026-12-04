Expérience 2 : la baseline LeJEPA face aux images corrompues

Statut : les 5 seeds ont tourné (2 décembre, commit cdafcd2). Résultats et bilan dans `resultats.ipynb`.


Idée :

Entraîner la recette du pilote sans rien changer, sur le train propre, puis évaluer le backbone sur le test corrompu : les 19 corruptions de Hendrycks (15 du benchmark + 4 de validation) × 5 sévérités.
C'est la version « test » de exp_1_lejepa_corrupted_train : là-bas la corruption est dans le train et on teste sur du propre, ici le train est propre et la corruption est dans le test.

Cette expérience a deux rôles :
- décrire LeJEPA tel quel : à quelles corruptions il résiste, à partir de quelle sévérité il cède
- servir de référence LeJEPA pour le test corrompu : le CE se normalise par elle, et elle donne le bruit de mesure et la droite de robustesse effective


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

Les 2 baselines déjà évaluées sur le test corrompu (p0_s0 et p0_s1 de exp_1_lejepa_corrupted_train) vont dans ce sens : contrast 0,87 → 0,83 → 0,75 aux sévérités 1, 4, 5 ; gaussian_blur 0,87 → 0,79 → 0,60 → 0,17 aux sévérités 1, 3, 4, 5 ; gaussian_noise déjà 0,81 à la sévérité 1 (0,874 sur le propre).
L'hypothèse a donc été formulée après avoir vu ces chiffres. Les 5 seeds la confirment ou non, et le vrai test serait d'ajouter une corruption aux vues (pas fait).


Conditions :

- recette du pilote, inchangée (`Config()` par défaut : Imagenette 128 px, ResNet-18, 200 epochs, λ = 0.02), train propre
- 5 seeds (0 à 4), soit ~45 min d'entraînement plus les évaluations
- seeds 0 et 1 : même configuration que p0_s0 et p0_s1 de l'exp 1. Ça sert de contrôle de reproductibilité (pas au bit près : cudnn.benchmark, TF32)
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


Résultats (détail et figures dans `resultats.ipynb`) :

1. LeJEPA encaisse bien des images **d'entraînement** abîmées (exp 1), mais pas des images **de test** abîmées : −19 points en moyenne sur les 15 corruptions × 5 sévérités, jusqu'à 0,20.
2. Il résiste à ce que ses augmentations couvrent (couleur, contraste, flou léger) et cède au reste (bruit, déformations, flou fort).
3. Seuils pour comparer d'autres modèles : environ 3,5 points de mCE, et 1,5 point au-dessus de la droite de robustesse effective.
4. Le Relative CE explose quand la baseline ne perd presque rien (brightness, saturate) : toujours le lire avec la précision brute.

Limites : un seul dataset (10 classes), un seul backbone, une seule recette ; les sévérités de Hendrycks ne se comparent pas d'une corruption à l'autre.
