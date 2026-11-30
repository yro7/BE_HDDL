# Comment on évalue un backbone auto-supervisé : SSL, JEPA, LeJEPA

But : savoir comment la littérature compare les modèles « embedding d'abord, tête ensuite », pour caler PROTOCOLE.md.
Trois niveaux : les modèles fondation SSL en général, puis la famille JEPA, puis LeJEPA. La dernière partie dit ce que ça change pour nous.

Les chiffres sont recopiés des papiers. *(à vérifier)* veut dire qu'on ne l'a pas lu dans le texte même (annexe, tableau mal extrait).


## 0. Le problème de fond

Un backbone SSL ne sort aucune prédiction. On n'évalue jamais le backbone seul, mais un triplet (backbone, tête, recette d'adaptation) sur une tâche.
Si on change la tête ou la recette, le classement peut changer. C'est pour ça que les papiers figent la recette, et une bonne partie des désaccords entre papiers vient de là.

Deux familles de mesures :
- **avec labels** : on entraîne une tête sur une tâche et on mesure la performance. C'est la seule qui donne un classement
- **sans labels** : statistiques sur les embeddings (rang, isotropie, valeur de la loss). Elles servent à choisir des hyperparamètres ou à expliquer un résultat, et doivent d'abord être validées contre la première famille


## 1. Modèles fondation SSL (backbone + tête)

### 1.1 Les protocoles, du moins au plus invasif

| Protocole | Ce qu'on entraîne | Ce que ça mesure | Exemples |
|---|---|---|---|
| kNN pondéré (cosinus, poids exp(sim/T), T = 0.07) | rien | structure locale de l'espace, sans hyperparamètre d'optimisation | InstDisc (k = 200), DINO (teste k = 10, 20, 100, 200) |
| Linear probe | une couche linéaire, backbone gelé | séparabilité linéaire de l'information utile | SimCLR, MoCo, DINO, DINOv2, I-JEPA, LeJEPA |
| Attentive probe | une cross-attention avec une query apprise sur tous les tokens, puis un linéaire | information présente dans les patch tokens mais perdue par un pooling fixe | V-JEPA, V-JEPA 2, Psomas et al. 2025 |
| Low-shot | probe (ou fine-tuning) avec 1 % / 10 % des labels, ou 1 à 10 images par classe | efficacité en labels | I-JEPA (1 % d'ImageNet), LeJEPA (1, 10, toutes) |
| Fine-tuning complet | tout le réseau | qualité comme initialisation, plus comme représentation | MAE, BEiT |

Linear probe et fine-tuning ne classent pas les modèles pareil. Le cas connu est MAE : moyen en linear probe, très bon en fine-tuning.
L'écart linéaire / attentif peut être énorme : V-JEPA ViT-L passe de 56.7 à 80.8 sur Kinetics-400 (Table 12). Psomas et al. 2025 annoncent jusqu'à +24.3 points sur des modèles à masquage (chiffre de la page projet).

### 1.2 Les détails qui changent les chiffres

- **Quelle feature** : token CLS, moyenne des patch tokens, ou concaténation des dernières couches. DINOv2 classe avec CLS + moyenne des patchs, et segmente avec les patchs des 4 dernières couches. I-JEPA n'a pas de CLS : moyenne des patchs. LeJEPA (README) concatène le CLS des 2 dernières couches.
- **Avant ou après le projecteur** : on évalue toujours avant. Le projecteur est jeté (dans SimCLR, la représentation avant le projecteur est nettement meilleure).
- **Normalisation dans la tête** : LayerNorm ou BatchNorm avant le linéaire (DINO, LeJEPA).
- **Recette fixe ou balayée** : DINOv2 balaie le learning rate et le choix des couches par modèle *(à vérifier, annexe B.3)*. LeJEPA garde une seule config pour tous les modèles, les siens et les baselines. Si on balaie, il faut le faire sur un split de validation et jamais sur le test.
- **Augmentations pendant l'entraînement du probe**, ou features en cache sans augmentation. Ça change les chiffres de quelques points.

### 1.3 Les suites de benchmarks

- **ImageNet-1k**, linear et kNN : le chiffre de tête de chaque papier
- **Transfert linéaire** sur des petits datasets (Food, CIFAR-10/100, Cars, Aircraft, DTD, Pets, Flowers…), plus iNaturalist et Places205
- **VTAB** : 19 tâches de 1000 exemples chacune, en trois groupes (naturelles, spécialisées, structurées)
- **Tâches denses** : segmentation (ADE20K, VOC), profondeur (NYUv2), détection (COCO)
- **Tâches « bas niveau »** : Clevr/Count et Clevr/Dist (protocole VISSL), utilisées par I-JEPA
- **Robustesse et OOD** : ImageNet-A, -R, -Sketch, -C. DINOv2 le fait avec un linear probe sur features gelées (Table 6) : **c'est un précédent direct pour notre protocole**

Ce qu'on sait sur ces suites :
- Ericsson et al. 2021 (13 modèles, 40 tâches) : le top-1 ImageNet prédit bien la classification à beaucoup d'exemples, de moins en moins le few-shot, la détection et le dense. Aucune méthode SSL ne gagne partout.
- Marks et al. 2025 (26 modèles, 11 datasets) : une bonne partie des écarts vient de l'architecture du backbone, pas de la méthode SSL. Donc on ne compare des méthodes qu'à architecture égale.
- Dubois et al. 2023 (169 modèles) : un chiffre de linear probe mélange quatre sources d'erreur. Approximation, utilisabilité de la représentation, généralisation du probe, généralisation de l'encodeur.

### 1.4 Métriques sans labels

- **RankMe** (Garrido et al. 2023) : rang effectif, exp de l'entropie des valeurs singulières normalisées. Choisit les hyperparamètres presque aussi bien que les labels pour les méthodes joint-embedding. Limite : proche du rang plein, il ne suit plus la performance.
- **LiDAR** (Thilak et al. 2024) : rang de la matrice LDA du problème auto-supervisé (une classe par image, ses vues augmentées comme échantillons). Corrèle bien mieux que RankMe. Sur I-JEPA, le rang gonfle en début d'entraînement puis chute, et le pic de performance est loin du pic de rang.
- **α-ReQ** (Agrawal et al. 2022) : vitesse de décroissance du spectre.
- **Alignment / uniformity** (Wang & Isola 2020).

Toutes ces métriques sont validées de la même façon : corrélation de rang (Spearman) avec le linear probe, sur un ensemble de runs. Une métrique sans labels n'a de valeur chez nous que si on refait ce test sur nos runs.

### 1.5 SSL et corruptions

- **Zhong et al. 2022** : c'est le seul papier trouvé qui sépare corruption au test et corruption dans les données de pré-entraînement. Au test, le contrastif est en général plus robuste que le supervisé. Au pré-entraînement, il est plus robuste aux corruptions au niveau du dataset, mais **moins robuste aux corruptions pixel et patch**. C'est exactement la question de l'exp 1.
- **Van Assel et al. 2025** (2505.12477) : SimCLR, BYOL et VICReg sur CIFAR-10 avec les corruptions d'ImageNet-C. Le SSL se dégrade plus vite que le supervisé. Ajouter du bruit aux augmentations aide dans 60 à 85 % des configurations selon la méthode *(à vérifier)*.


## 2. La famille JEPA

### 2.1 Ce qui change par rapport au SSL classique

- **Pas d'invariance imposée aux augmentations** (I-JEPA n'utilise que du masquage). Du coup I-JEPA ajoute des tâches bas niveau (Clevr) pour montrer que l'information locale est gardée.
- **Quel encodeur** : I-JEPA et V-JEPA évaluent l'encodeur cible (EMA). Le prédicteur est jeté.
- **Pas de CLS** : moyenne des patchs (I-JEPA) ou attentive probe (V-JEPA, V-JEPA 2). V-JEPA explique que sa loss ne produit pas de features linéairement séparables une fois moyennées.
- **L'évaluation gelée est le cas principal** : un même backbone doit servir à beaucoup de tâches sans fine-tuning.
- **Le coût compte** : I-JEPA ViT-H/14 demande moins de 1200 GPU-heures, plus de 10 fois moins que MAE ViT-H/14.
- **On peut aussi évaluer le prédicteur**, ce qui n'existe pas ailleurs. Par la surprise (violation d'attente : V-JEPA atteint 98 % zero-shot sur IntPhys, Garrido et al. 2025) ou par la planification (V-JEPA 2-AC sur un bras robot, PhiJEPA sur PushT).
- **Les métriques sans labels marchent moins bien** : d'après LiDAR, RankMe est mal corrélé à la performance pour I-JEPA et data2vec.

### 2.2 Chiffres de référence

| Modèle | Protocole | Résultat |
|---|---|---|
| I-JEPA ViT-H/14 | linear IN-1k | 79.3 (ViT-H/16 en 448 px : 81.1), Table 1 |
| I-JEPA ViT-H/14 | IN-1k avec 1 % des labels | 73.3 (MAE ViT-H/14 : 71.5), Table 2 |
| I-JEPA ViT-H/14 | transfert linéaire | CIFAR-100 87.5, Places205 58.4, iNat18 47.6, Table 3 |
| I-JEPA ViT-H/14 | Clevr | Count 86.7, Dist 72.4, Table 4 |
| V-JEPA ViT-H/16 | attentive, gelé | K400 81.9, SSv2 72.2, IN-1k 77.9 |
| V-JEPA 2 | attentive, gelé | SSv2 77.3, EK100 R@5 39.7, plus VidQA et planification robot |

Ni I-JEPA, ni V-JEPA, ni V-JEPA 2 n'évaluent la robustesse aux corruptions.

### 2.3 Ce que la théorie dit sur le bruit

- **Littwin et al. 2024** : dans un réseau linéaire profond, JEPA apprend d'abord les features « influentes » (fort coefficient de régression). MAE apprend d'abord celles de forte variance, même bruitées. Ce biais n'apparaît qu'avec un encodeur profond.
- **Van Assel et al. 2025** : quand les features inutiles ont une grande amplitude, le joint-embedding vaut mieux que la reconstruction, parce que sa condition d'alignement est plus faible. Mais il faut une force d'alignement minimale.

Dans ces deux papiers, le bruit est ce qui change entre les vues. Une corruption figée dans le dataset est la même dans toutes les vues, donc ces résultats ne la couvrent pas. C'est l'hypothèse de l'exp 1.


## 3. LeJEPA

### 3.1 Le protocole du papier

- **Protocole principal** : linear probe sur backbone gelé. Il y a aussi du few-shot (1, 10 et toutes les images par classe) sur 8 datasets (DTD, Aircraft, Cars, CIFAR-10/100, Flowers102, Food, Pets). Le fine-tuning complet n'apparaît que sur Galaxy10.
- **Recette du probe** (README) : CLS des 2 dernières couches concaténés (moyenne des patchs s'il n'y a pas de CLS), LayerNorm, AdamW, weight decay 1e-6, même schedule que le pré-entraînement. Une seule config pour tous les modèles.
- **kNN et probes non linéaires** : traités en théorie (Sec. 3.2). La gaussienne isotrope minimise le risque dans le pire cas pour le linéaire comme pour le kNN.
- **Pré-entraînement** : 2 vues globales (224 px) et 6 locales (96 px dans le papier, 98 dans le README), λ = 0.05, batch ≥ 128, 1024 slices dans le papier (256 dans le code).

### 3.2 Les comparaisons

- **Stabilité entre architectures** : environ 50 architectures de 8 familles sur ImageNet-10, toutes entre 91.5 et 95 % en linear probe, avec les mêmes hyperparamètres.
- **Ablations** (ImageNet-100, ResNet-50, 400 epochs, Table 1) : de 64.5 % (1 seule vue globale) à 75.8 %. Le batch va de 72.2 % (128) à 74.7 % (512).
- **ImageNet-1k** : ViT-L, 100 epochs, 77.1 % (online probe). L'abstract annonce 79 % avec un ViT-H/14, qu'on n'a pas retrouvé dans le corps du papier.
- **Contre I-JEPA** (few-shot, Table 2, colonne « toutes ») : LeJEPA ViT-L (304 M paramètres, 100 epochs) fait 79.48, I-JEPA ViT-H (632 M, 300 epochs) 78.50. Les budgets ne sont pas égaux. I-JEPA + StoP (80.70) et I-JEPA pré-entraîné sur 22K (80.82) font mieux.
- **In-domain** : pré-entraîner LeJEPA directement sur un petit dataset (Galaxy10, 11 000 images) bat le transfert de DINOv2 et DINOv3. C'est l'argument « pas besoin de modèle fondation pour un domaine spécifique ».

### 3.3 La loss comme métrique sans labels

- Corrélation de Spearman d'environ 85 % entre la loss d'entraînement et l'accuracy du linear probe. Elle monte à environ 99 % avec loss / λ^α, α ≈ 0.4 (Eq. 10, Fig. 11) *(à vérifier)*.
- Elle est mesurée en faisant varier lr, weight decay, epochs et λ, sur données propres (ImageNet-1k, ViT-B).
- Rien ne dit qu'elle tient quand on change les données d'entraînement, comme dans notre exp 1. C'est déjà prévu dans PROTOCOLE.md : il faut le tester, en recalculant la loss sur le même jeu pour tous les modèles.

### 3.4 Évaluation qualitative

PCA des features de la dernière couche, segmentation par seuil sur l'attention du CLS. Uniquement visuel : il n'y a pas de mIoU.

### 3.5 Ce que le papier ne mesure pas

- **Aucune robustesse aux corruptions ou à l'OOD** : on n'a rien trouvé. Notre sujet comble donc un vrai trou.
- **Pas de barres d'erreur systématiques**. La Fig. 12 parle de « 33 seeds », sans doute une coquille.

### 3.6 Suites et critiques (2026)

- **Das & Chaudhari** (2611.31216, novembre 2026) :
  - SIGReg accepte comme gaussiens des batchs dont le rang est effondré à 48 sur 64, et même à 32 sur 64 dans 90 % des batchs. Plus de slices n'aide pas, un plus gros batch si. **La statistique SIGReg ne détecte donc pas un effondrement partiel.**
  - Ils mesurent l'anisotropie par le participation ratio (tr Σ)² / tr(Σ²), qui vaut d seulement si les embeddings sont isotropes.
  - Le terme d'alignement couple la norme et la direction des features, donc il entre en conflit avec SIGReg.
  - LeJEPA ViT-B/16, 100 epochs sur IN-1k : 72.1 % dans leur reproduction.
- **Klindt, LeCun & Balestriero** (2605.26379, NeurIPS 2026) : ils mesurent l'identifiabilité linéaire, c'est-à-dire le R² d'une régression entre les vrais facteurs latents et l'embedding, sur données synthétiques. Sur ImageNet-X (9 facteurs de variation, ViT-B/16), LeJEPA fait 0.677, devant DINO et iBOT.
- **PhiJEPA** (2611.27516) :
  - La colonne « Corr. » est une moyenne sur 5 corruptions à sévérité 3 (bruit gaussien, flou, JPEG, contraste, luminosité), avec un attentive probe.
  - PhiJEPA passe de 54.3 à 64.9, mais iBOT fait 71.5 (Tab. 15).
  - Sous une occultation de 50 %, PhiJEPA fait moins bien que la baseline (47.1 contre 50.9).
  - Une seule run par config.
- **LeAVJEPA** (2610.06226, audio-visuel) : le poids de SIGReg compte. 0.03 et 0.05 donnent la même chose, 0.10 dégrade nettement.


## 4. Ce que ça change pour nous

Par ordre d'importance.

1. **Valider les métriques sans labels avant de s'en servir.**
   - D'après Das & Chaudhari, la statistique SIGReg ne voit pas un effondrement de rang partiel. D'après LiDAR, RankMe suit mal la performance des JEPA.
   - Pour le rang, on garde RankMe et on ajoute le participation ratio : c'est la même SVD, en deux lignes.
   - Pendant le pilote, on calcule le Spearman de chaque métrique contre le linear probe sur tous nos runs. Une métrique mal corrélée passe en annexe.

2. **Robustesse effective en plus du Relative mCE.**
   - On garde les checkpoints intermédiaires de la baseline p = 0 (par exemple aux epochs 25, 50, 100, 200…). Ils donnent des modèles de plus en plus précis, sans aucune intervention.
   - Ils tracent la droite accuracy propre → accuracy corrompue (Taori et al. 2020). Une intervention ne « rend robuste » que si son point est au-dessus de cette droite.
   - Ça ne coûte rien, et ça répond directement à la critique « la robustesse vient de l'accuracy propre ».

3. **Attention au Relative mCE normalisé par notre baseline.**
   - Le dénominateur est Σ_s (E_s − E_propre) de la baseline. Il est proche de 0 pour les corruptions faciles (luminosité, par exemple), et le ratio explose.
   - Toujours donner aussi l'accuracy brute par corruption.

4. **La feature évaluée.**
   - `Encoder.features` prend le CLS de la dernière couche après LayerNorm. C'est ce que donne timm avec `num_classes=0` (vérifié : `global_pool='token'`).
   - Le README de LeJEPA concatène le CLS des 2 dernières couches. Pour comparer nos chiffres aux leurs, il faudrait faire pareil. Sinon, l'écrire dans le JSON.
   - Le ViT du pilote a un RankMe de 17 / 384 (lr 2e-3) : son CLS est de faible rang. Ça vaut le coup de comparer avec la moyenne des patchs.

5. **Ajouter Zhong et al. 2022 à BIBLIOGRAPHY.md.** C'est la seule référence qui sépare corruption au pré-entraînement et au test pour du SSL, et elle va dans le sens de l'hypothèse de l'exp 1.

6. **Variance du probe.** Avec les features en cache, relancer le probe sur 3 seeds ne coûte presque rien. Ça sépare la variance du probe de celle de l'entraînement (le terme « généralisation du probe » de Dubois et al.).

7. **Optionnel** :
   - un linear probe à 1 % et 10 % des labels, gratuit sur les features en cache. LeJEPA le rapporte, et le bruit pourrait toucher plus l'efficacité en labels que l'accuracy pleine ;
   - un attentive probe sur un seul run, pour vérifier que le classement ne change pas avec le linéaire.

Déjà conformes à la littérature, à garder : kNN k = 20, T = 0.07 (DINO). Probe LayerNorm + linéaire, AdamW, weight decay 1e-6, une recette fixe pour tous (README LeJEPA). Probe entraîné sur le train propre puis appliqué à tous les tests (protocole ImageNet-C de DINOv2). Pas de comparaison de loss entre données différentes.

### Vu en passant dans nos docs

- **exp_1 README**, « t-SNE (cf Figure 2 de 2505.12477) » : dans la v2 du papier, la Figure 2 n'est pas un t-SNE. C'est une expérience Fashion-MNIST (écart de loss propre / corrompu en fonction de n). Le fog n'apparaît que dans des heatmaps CIFAR-10 (Fig. 6) *(à vérifier sur le PDF, peut-être une différence entre v1 et v2)*.
- **IDEAS.md, StoP** : StoP bruite les positions des tokens masqués dans le prédicteur d'I-JEPA. Le LeJEPA images n'a ni prédicteur ni tokens masqués : la « prédiction », c'est l'écart de chaque vue à la moyenne des vues (`lejepa_loss`). Il faut donc dire sur quoi on met le bruit avant d'implémenter.
- **IDEAS.md, PhiJEPA** : le 54 → 65 % est correct (attentive probe, Tab. 15). On peut ajouter qu'iBOT fait 71.5 % et que PhiJEPA fait moins bien sous occultation.


## Sources

SSL en général
- Ericsson, Gouk, Hospedales (2021), How Well Do Self-Supervised Models Transfer? — [arXiv:2011.13377](https://arxiv.org/abs/2011.13377)
- Dubois, Hashimoto, Liang (2023), Evaluating Self-Supervised Learning via Risk Decomposition — [arXiv:2302.03068](https://arxiv.org/abs/2302.03068)
- Marks et al. (2025), A Closer Look at Benchmarking Self-Supervised Pre-training with Image Classification — [arXiv:2407.12210](https://arxiv.org/abs/2407.12210)
- Oquab et al. (2023), DINOv2 — [arXiv:2304.07193](https://arxiv.org/abs/2304.07193)
- Caron et al. (2021), DINO — [arXiv:2104.14294](https://arxiv.org/abs/2104.14294)
- Psomas et al. (2025), Attention, Please! Revisiting Attentive Probing Through the Lens of Efficiency — [arXiv:2506.10178](https://arxiv.org/abs/2506.10178)
- Garrido et al. (2023), RankMe — [arXiv:2210.02885](https://arxiv.org/abs/2210.02885)
- Thilak et al. (2024), LiDAR — [arXiv:2312.04000](https://arxiv.org/abs/2312.04000)
- Zhong et al. (2022), Is Self-Supervised Learning More Robust Than Supervised Learning? — [arXiv:2206.05259](https://arxiv.org/abs/2206.05259)

JEPA
- Assran et al. (2023), I-JEPA — [arXiv:2301.08243](https://arxiv.org/abs/2301.08243)
- Bardes et al. (2024), V-JEPA — [arXiv:2404.08471](https://arxiv.org/abs/2404.08471)
- Assran et al. (2025), V-JEPA 2 — [arXiv:2506.09985](https://arxiv.org/abs/2506.09985)
- Garrido et al. (2025), Intuitive physics understanding emerges from self-supervised pretraining on natural videos — [arXiv:2502.11831](https://arxiv.org/abs/2502.11831)
- Littwin et al. (2024), How JEPA Avoids Noisy Features — [arXiv:2407.03475](https://arxiv.org/abs/2407.03475)
- Van Assel et al. (2025), Joint Embedding vs Reconstruction — [arXiv:2505.12477](https://arxiv.org/abs/2505.12477)

LeJEPA
- Balestriero & LeCun (2025), LeJEPA — [arXiv:2511.08544](https://arxiv.org/abs/2511.08544) · code : https://github.com/rbalestr-lab/lejepa
- Das & Chaudhari (2026), LeJEPA Features Are Not Isotropic, and Should Not Be — [arXiv:2611.31216](https://arxiv.org/abs/2611.31216)
- Klindt, LeCun, Balestriero (2026), When Does LeJEPA Learn a World Model? — [arXiv:2605.26379](https://arxiv.org/abs/2605.26379)
- Yamada & Tsai (2026), PhiJEPA — [arXiv:2611.27516](https://arxiv.org/abs/2611.27516)
- LeAVJEPA (2026) — [arXiv:2610.06226](https://arxiv.org/abs/2610.06226)
