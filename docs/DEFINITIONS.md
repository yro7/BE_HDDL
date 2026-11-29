# Définitions : bruit, robustesse, évaluation

Ce fichier fixe le vocabulaire et les métriques. Chaque choix est marqué :
- **[papier]** : repris de Hendrycks & Dietterich 2019 (arXiv:1903.12261) ou de son code `make_cifar_c.py`
- **[choix]** : choix de l'équipe, à valider

## 1. Corruption

Une corruption est une transformation `c(type, sévérité)` appliquée à l'image, qui ne change pas son contenu sémantique (la classe reste la même).
On regarde des entrées corrompues, pas des étiquettes corrompues.

**Bruit gaussien [papier]** : `x' = clip(x + sigma * eps, 0, 1)`, avec `x` dans [0, 1] et `eps ~ N(0, I)` tiré indépendamment par pixel et par canal.
Valeurs de sigma de CIFAR-10-C, sévérités 1 à 5 : `0.04, 0.06, 0.08, 0.09, 0.10`.
Pour ImageNet-C les valeurs sont plus grandes (0.08 à 0.38), ne pas les mélanger.
Dans le script officiel l'image est convertie en uint8 par troncature, sans arrondi. On fait pareil pour le train bruité figé, pour rester comparable à CIFAR-10-C.

**Où est appliqué le bruit [choix]**, trois cas à ne jamais confondre :
1. *statique à l'entraînement* : le bruit est tiré une fois par image (seed fixée), sauvegardé, identique à chaque epoch ;
2. *à la volée* : le bruit est retiré à chaque passage de l'image ;
3. *au test seulement* : entraînement propre, test bruité.

Point à trancher : l'augmentation d'I-JEPA fait un recadrage puis un redimensionnement. Si le bruit est posé avant, le redimensionnement le lisse ; si on le pose après, c'est un autre bruit. Pour le bruit statique il est forcément posé avant.

**Autres corruptions [papier]** : 15 de benchmark, par famille.
- bruit : gaussian, shot, impulse
- flou : defocus, glass, motion, zoom
- météo : snow, frost, fog, brightness
- numérique : contrast, elastic, pixelate, jpeg

4 corruptions de validation, une par famille : speckle noise, gaussian blur, spatter, saturate.
Le papier décourage d'entraîner sur ses corruptions et demande de dire clairement si on l'a fait. Nous entraînons volontairement sur du bruit gaussien (c'est le sujet), donc toutes les autres corruptions sont « non vues » et le bruit gaussien est « vu ».

## 2. Robuste : ce qu'on mesure

Soit `E(f, c, s)` l'erreur de classification du modèle `f` sous la corruption `c`, sévérité `s` (erreur = 1 − accuracy de la sonde, section 3).
`E_clean(f)` est son erreur sur le test propre.

1. **Performance absolue** : accuracy en fonction de sigma, courbe complète.
2. **Dégradation relative** : `(acc_propre − acc_bruitée) / acc_propre`. Elle sépare « le modèle est plus précis » de « le modèle perd moins ».
3. **Corruption Error [papier, référence modifiée]** :
   `CE(f, c) = somme_s E(f, c, s) / somme_s E(ref, c, s)`.
   Le papier prend AlexNet comme `ref`. **[choix]** nous prenons notre I-JEPA entraîné sur données propres : le modèle propre a donc CE = 100 % par construction, et CE < 100 % veut dire « plus robuste que le propre ».
4. **Relative CE [papier, même changement de référence]** :
   `somme_s (E(f, c, s) − E_clean(f)) / somme_s (E(ref, c, s) − E_clean(ref))`.
   Dénominateur proche de 0 pour une corruption presque sans effet : on l'exclut de la moyenne et on le signale.
5. **mCE et Relative mCE [papier]** : moyenne des CE et des Relative CE sur les corruptions. On les rapporte **séparément** pour les corruptions vues (bruit gaussien) et non vues (les autres), jamais mélangées.
6. **Mécanisme dans l'espace latent [choix]** :
   - similarité cosinus `cos(f(x), f(x'))` entre image propre et image bruitée ;
   - rang effectif (RankMe, Garrido et al. 2023, arXiv:2210.02885 : exp de l'entropie des valeurs singulières normalisées des features), pour repérer un effondrement ;
   - sonde « propre ou bruité » : une sonde linéaire gelée prédit si l'image était bruitée. Si elle y arrive, les features encodent le bruit.
7. **Prédictions qui changent [papier, adapté]** : le papier définit un flip rate sur des séquences (ImageNet-P). Nous reprenons l'idée simple : part des images dont la classe prédite change entre propre et bruité.

Avertissement du papier : l'amélioration de robustesse est surtout expliquée par une meilleure accuracy propre. D'où la dégradation relative et le Relative mCE, et la règle : on ne conclut qu'avec plusieurs seeds, et en regardant si l'effet dépasse ce que l'accuracy propre seule prédit.

## 3. Évaluation : pas de décodeur

I-JEPA n'a pas de décodeur de pixels. Il prédit des représentations de blocs masqués avec un prédicteur, appris avec la loss entre cette prédiction et la sortie d'un encodeur cible en moyenne mobile (EMA). Une fois l'entraînement fini, le prédicteur est jeté.

Ce qu'on évalue est l'**encodeur cible**, gelé, dont on moyenne les tokens de patch (papier I-JEPA, annexe A.1 : « We use the target-encoder for evaluation and average pool its output »). La « tête » est une sonde sur ses features :
- kNN sur les features (pas d'entraînement) ;
- sonde linéaire, entraînée une fois sur le train propre, puis appliquée à tous les jeux de test ;
- tâche : classification des 10 classes de CIFAR-10 (si ce dataset est retenu).

Trois régimes d'entraînement de la tête, d'après ROADMAP.md :
- a) bruit seulement à l'entraînement du backbone, tête entraînée sur propre ;
- b) backbone entraîné propre, tête entraînée sur données bruitées ;
- c) bruit pour les deux.

Le papier I-JEPA n'entraîne un décodeur de pixels (cadre RCDM) que pour visualiser ce que le prédicteur représente (section 8). Il ne sert ni à l'entraînement ni à une évaluation chiffrée. Un décodeur pour visualiser ce que l'encodeur garde du bruit est possible mais hors des métriques et **non décidé**.

## 4. Protocole de comparaison

- mêmes données, même backbone, mêmes hyperparamètres, même nombre d'epochs pour tous les modèles comparés ;
- seulement un facteur qui change à la fois ;
- au moins 3 seeds, moyenne et écart-type ;
- test = CIFAR-10-C officiel (50 000 images par corruption, 5 sévérités empilées de 10 000, labels répétés) et test propre ;
- aucun choix d'hyperparamètre fait sur le test ;
- chaque run écrit un JSON avec sa configuration, le hash du commit, les temps par epoch et le temps total.
