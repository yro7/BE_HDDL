Pilote (exp 0) :

Choisir le dataset et la taille de modèle max avant de lancer les vraies expériences.
Au passage : fixer la recette d'entraînement et celle d'évaluation, et vérifier que notre code fait la même chose que le code officiel.

Une vingtaine de runs, environ 20 h de GPU sur une L40S (46 Go), les 27 et 28/11.
Les runs servent à décider, ils ne sont pas versionnés : JSON, logs et checkpoints restent en local (results/exp_0_pilote/, $HDDL_RUNS/exp_0_pilote/).


Décision:

- dataset : Imagenette en 128 px (10 classes, 9 469 images de train, 3 925 de test)
- backbone : ResNet-18 pour toutes les expériences
- taille max : ResNet-50 (24 M de paramètres), si on veut tester l'effet de la taille du modèle
- 200 epochs
- 3 seeds par config. Un écart de moins d'1 point de linear probe entre deux conditions n'est pas interprétable

Budget : un run ResNet-18 = 10 min, entraînement et éval compris. L'exp 1 (15 runs) tient en 2 h 30. En ResNet-50, environ 7 h.


Recette retenue:

Entraînement, celle de l'exemple minimal officiel (MINIMAL.md du dépôt rbalestr-lab/lejepa) :
- AdamW, lr 2e-3, weight decay 5e-4, batch 256, warmup 1 epoch puis cosine jusqu'à lr / 2
- V = 4 vues, λ = 0.02, projection en 16 dims
- augmentations de MINIMAL.md, calculées sur GPU

Évaluation, backbone gelé, sur feat (la sortie du backbone, avant la tête) :
- kNN : k = 20, similarité cosinus, température 0.07, sur le train propre
- linear probe : LayerNorm + Linear, AdamW lr 1e-3, weight decay 1e-6, 100 epochs, batch 1024, cosine, seed 0, entraîné sur le train propre
- l'online probe (entraîné pendant le pré-entraînement) sert au suivi, pas aux comparaisons : il est en général sous le linear probe, jusqu'à 11 points sur Tiny-ImageNet


1. Notre code fait-il la même chose que le code officiel ?

Oui.

Tests unitaires : même SIGReg et même loss à la décimale près, même encodeur (26 952 592 paramètres, poids chargés en strict, sorties identiques).
Seule différence : l'init de la tête (std 0.020 chez eux, 0.029 chez nous).
Augmentations proches : on a un peu plus de hautes fréquences (+8 %) et un peu moins de contraste (-4 %).

A/B de bout en bout : le code officiel, copié tel quel et juste branché sur nos données, contre le nôtre, même recette.
Seuil fixé avant de lancer : si l'officiel fait mieux de plus de 5 points d'online probe, on a un bug.

| ViT-S/16, lr 2e-3, 100 epochs | officiel | nous |
|---|---|---|
| online probe | 0.654 | 0.641 |
| linear probe | 0.698 | 0.696 |
| kNN | 0.690 | 0.697 |
| RankMe | 16 / 384 | 17 / 384 |

Écarts dans le bruit, et pas tous dans le même sens.
Le code officiel est environ 7 fois plus lent chez nous (ordre de grandeur, il partageait le GPU) : ses augmentations tournent sur CPU (torchvision, 8 cœurs).

Reproduction : la config exacte de MINIMAL.md (ViT-S/8, 800 epochs) avec notre code donne 0.899 d'online probe, pour 0.907 annoncés.
Moins d'1 point d'écart avec une seule seed : c'est reproduit.


2. Quel dataset ?

| config | linear | kNN | temps d'entraînement |
|---|---|---|---|
| Imagenette, ResNet-18, 200 ep | 0.873 | 0.862 | 9.5 min |
| CIFAR-10, ResNet-18, 200 ep | 0.886 | 0.873 | ~30 min (1) |
| CIFAR-10, ResNet-18, 400 ep | 0.897 | 0.892 | 60 min |
| CIFAR-10, ViT-S/4, 200 ep | 0.913 | 0.891 | 101 min |
| Tiny-ImageNet, ResNet-18, 100 ep | 0.438 | 0.321 | 108 min |
| Tiny-ImageNet, ViT-S/8, 100 ep | 0.438 | 0.324 | 102 min |

(1) estimé avec le bench (0.148 min / epoch). Le run a partagé le GPU avec l'A/B et a mis 41 min.

Tiny-ImageNet est éliminé : 2 h par run pour 44 %. En partant de si bas, les corruptions écraseront les écarts entre conditions.

Imagenette plutôt que CIFAR-10 :
- 3 fois moins cher à qualité proche (ResNet-18, 200 epochs : 10 min contre 30). CIFAR-10 monte plus haut (0.913 avec un ViT-S/4), mais pour 10 fois le prix
- 128 px au lieu de 32 : les corruptions de Hendrycks sont faites pour ImageNet, et plusieurs sont dégénérées à 32 px (fog, frost, zoom blur)
- le PROTOCOLE dit qu'à égalité, on prend les plus grandes images
- le modèle de départ est assez bon pour que les dégradations soient lisibles : kNN 0.862 en 200 epochs, déjà dans la fourchette des benchmarks SSL de Lightly pour un ResNet-18 à 800 epochs (0.845 à 0.902)

Ce qu'on perd : CIFAR-10-C est un benchmark tout fait, comparable à la littérature. Pour Imagenette, le test corrompu est à générer nous-mêmes.
Ça coûte peu : environ 4 ms par image à 128 px, 0.1 min pour tout le train sur 8 cœurs.
Et le PROTOCOLE normalise le mCE par notre propre modèle, pas par AlexNet, donc la comparaison à la littérature n'était pas le but.


3. Combien d'epochs ?

Imagenette, ResNet-18 :

| epochs | linear | kNN | RankMe | temps |
|---|---|---|---|---|
| 200 | 0.873 | 0.862 | 234 / 512 | 9.5 min |
| 400 (3 seeds) | 0.877 ± 0.005 | 0.868 ± 0.006 | 307 / 512 | 18.6 min |
| 800 | 0.857 | 0.857 | 352 / 512 | 36.8 min |

200 et 400, c'est pareil : l'écart est plus petit que l'écart-type entre seeds.
À 800 on perd 2 points, environ 4 écarts-types. Hypothèse, sur une seule seed : avec 9 469 images, un entraînement trop long finit par abîmer les features.
Donc 200 epochs.

Sur CIFAR-10 c'est l'inverse, passer de 200 à 400 epochs aide (+1.1 point de linear, +1.9 en kNN). Il y a 5 fois plus d'images.


4. Quelle taille de modèle ?

Imagenette, 128 px :

| backbone | params | epochs | linear | kNN | temps | mémoire |
|---|---|---|---|---|---|---|
| ResNet-18 | 11 M | 400 | 0.877 ± 0.005 | 0.868 | 18.6 min | 5.7 Go |
| ResNet-50 | 24 M | 400 | 0.890 | 0.875 | 54.8 min | 16.1 Go |
| ViT-S/16, lr 5e-4 | 22 M | 800 | 0.876 | 0.862 | ~82 min (1) | 13.2 Go |
| ViT-B/16, lr 5e-4 | 86 M | 400 | 0.873 | 0.856 | 111 min | 7.8 Go (2) |
| ViT-S/8, lr 2e-3 (MINIMAL.md) | 22 M | 800 | 0.900 | 0.888 | 326 min | 11.9 Go (2) |

(1) estimé avec le bench, le run a partagé le GPU. (2) avec gradient checkpointing.

- la mémoire ne limite jamais, tout tient dans 46 Go
- grossir un ViT ne sert à rien sur 9 469 images : le ViT-B fait comme le ResNet-18, pour 6 fois le temps
- le meilleur modèle est le ViT-S/8 de MINIMAL.md (0.900), mais il coûte 34 fois plus que le ResNet-18 à 200 epochs, pour 2 à 3 points. 15 runs = 80 h, hors budget
- le ResNet-50 est la seule montée en taille qui rapporte : +1.3 point (environ 2.5 écarts-types), pour 3 fois le prix

Taille max visable : ResNet-50. Techniquement on peut aller jusqu'au ViT-B (86 M), mais il n'apporte rien sur ce dataset.

Learning rate (Imagenette, 100 epochs, une seed) :
- ResNet-18 : 2e-3 donne 0.851, 5e-4 donne 0.826. On garde 2e-3
- ViT-S/16 : 2e-3 donne 0.696 avec un rang effondré (17 / 384), 5e-4 donne 0.762. Le code officiel s'effondre pareil en patch 16 (cf l'A/B), donc ça vient de la recette, pas de notre code. En patch 8, 2e-3 marche (MINIMAL.md)


5. Ce que valent les métriques

Plancher : un réseau jamais entraîné, évalué pareil, fait déjà 0.37 à 0.40 de linear probe (le hasard est à 0.10), sur Imagenette comme sur CIFAR-10.
LeJEPA ajoute environ 50 points.
Pour l'exp 1 : un modèle entraîné sur données corrompues qui retombe vers 0.39 ne vaut pas mieux qu'un réseau aléatoire.

Bruit entre seeds : 0.5 point de linear probe (ResNet-18, 3 seeds). D'où la règle : pas de conclusion sur moins d'1 point.

La loss LeJEPA comme diagnostic sans labels (le PROTOCOLE demandait de le vérifier) :
- bug trouvé au passage : le test d'Imagenette est rangé par classe, et test_loss() le découpait en batchs contigus, donc 1 ou 2 classes par batch. SIGReg y explose (loss de test ~0.9 au lieu de ~0.15), et d'autant plus que le modèle sépare bien les classes
- corrigé dans src/train.py (batchs mélangés, seed fixe), et loss recalculées sur les checkpoints. CIFAR-10 et Tiny-ImageNet n'étaient pas touchés. Les test_lejepa des JSON d'Imagenette sont faux, les bonnes valeurs sont dans test_loss_melange.json
- avec la loss corrigée : corrélation de rang de -0.83 avec le linear probe sur les 13 runs Imagenette (p < 0.001). Sans les 4 runs courts à 100 epochs, elle tombe à -0.49 (p = 0.18)
- donc la loss repère un run raté, elle ne classe pas des runs proches

RankMe : pas corrélé au linear probe (+0.43, p = 0.14).
Un ViT-S/16 jamais entraîné a un rang de 123, le meilleur modèle (ViT-S/8) 78, celui qui s'est effondré 17.
Ça ne sert qu'à repérer un effondrement franc.


6. Ce qui reste à vérifier

- tous les points n'ont qu'une seed, sauf le ResNet-18 à 400 epochs
- le ResNet-50 n'a pas été testé à 200 epochs
- le PROTOCOLE demande de vérifier que les métriques séparent p = 0 et p = 1 mieux que le bruit entre seeds. Pas fait ici, le pilote n'a pas de données corrompues : c'est le premier run à faire dans l'exp 1
- imagecorruptions plante sur glass_blur, gaussian_blur et fog avec numpy 2, à patcher avant l'exp 1
