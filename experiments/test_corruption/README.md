Corruptions au test

Question :

Un LeJEPA entraîné sur des images propres encode-t-il de façon stable une image abîmée ? Et qu'est-ce qui, dans sa recette, décide de cette robustesse ?


Pourquoi ce dossier :

training_corruption montre que LeJEPA encaisse bien des images d'entraînement abîmées : à p = 0.25, aucune corruption ne coûte plus de 1,6 pt, et une backdoor ne passe qu'à 21 % avec la recette par défaut. Comparer des variantes de la recette sur cet axe ne mène pas loin, parce que la baseline n'y perd presque rien.
Les images abîmées au test, elles, coûtent cher. Les 2 baselines de training_corruption/exp_1, évaluées sur le test corrompu, passent de 0,874 sur le propre à 0,683 en moyenne (15 corruptions × 5 sévérités), et tombent à 0,17 (gaussian_blur), 0,22 (defocus_blur) et 0,32 (gaussian_noise) à la sévérité 5. Il y a de la marge pour comparer.


Ce qu'on teste, c'est le backbone :

- la sonde linéaire et le kNN sont entraînés sur le train propre, ne voient jamais d'image corrompue, et suivent la même recette pour tous les modèles. Quand l'accuracy baisse sur le test corrompu, c'est le backbone qui a envoyé l'image ailleurs dans l'espace latent
- l'invariance cos(f(x), f(c(x))) se calcule directement sur la sortie du backbone, sans label ni sonde. Sur les 2 baselines, elle classe les 95 conditions (19 corruptions × 5 sévérités) comme la sonde : Spearman 0,99 (linéaire contre kNN : 1,00)
- ne jamais entraîner la sonde sur des images corrompues : on mesurerait alors aussi son adaptation


Mesures, fixées avant de regarder :

E = 1 − accuracy de la sonde linéaire, c une corruption, s une sévérité (1 à 5), baseline = test_corruption/exp_1_baseline.
- CE(c) = Σ_s E(modèle, c, s) / Σ_s E(baseline, c, s) × 100
- Relative CE(c) = Σ_s [E(modèle, c, s) − E(modèle, propre)] / Σ_s [E(baseline, c, s) − E(baseline, propre)] × 100
- mCE et Relative mCE : moyennes sur les 15 corruptions du benchmark. Les 4 de validation (speckle_noise, gaussian_blur, spatter, saturate) sont données à part, comme corruptions jamais choisies d'avance

Métrique principale : accuracy propre + Relative mCE (PROTOCOLE.md). Pour expliquer : l'invariance, le CKA propre / corrompu, le kNN.
L'invariance se lit toujours avec l'accuracy propre : un backbone effondré est parfaitement invariant, il envoie tout au même endroit.


Comment comparer :

1. Une seule chose change à la fois (données, vues, régulariseur...), tout le reste est la recette de la baseline. « Qu'est-ce qui rend robuste » se lit comme : qu'est-ce qui, une fois changé ou retiré, fait bouger la robustesse ?
2. Des courbes sur les 5 sévérités, pas un seul point.
3. « Plus robuste » seulement si mCE et Relative mCE sont sous 100, avec un écart plus grand que le bruit entre seeds mesuré par la baseline.
4. Un changement qui fait varier l'accuracy propre se compare à accuracy propre égale : la droite de robustesse effective de la baseline (Taori et al. 2020) dit ce qu'on gagne juste en étant plus précis. Le critère d'appariement se fixe avant de regarder (training_corruption/exp_2 a montré qu'il peut changer la conclusion).
5. Toujours donner l'accuracy brute par corruption à côté des ratios : le Relative CE explose quand la baseline ne perd presque rien (brightness, saturate).


Expériences :

- exp_1_baseline : la recette inchangée, 5 seeds, tous les checkpoints sur le test corrompu. La référence de tout le dossier (résultats dans `exp_1_baseline/resultats.ipynb`)

Pistes pour la suite, une par ingrédient de LeJEPA :
- données : déjà mesuré. Les modèles de training_corruption/exp_1 évalués sur le test corrompu (test_corrompu.ipynb) : entraîné sur du bruit, le backbone devient invariant à ce bruit (0,52 → 0,89 à la sévérité 5), mais perd 8 pts sur le propre
- vues : la même corruption tirée à la volée dans les augmentations, différente d'une vue à l'autre. Teste directement l'hypothèse « LeJEPA ignore ce qui change entre les vues »
- régulariseur : λ, et SIGReg remplacé par VICReg. Le seul levier qui a joué dans training_corruption/exp_2
