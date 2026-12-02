Expérience 2 : attaques par backdoor (travail préliminaire)

Statut : phase exploratoire, terminée. Les attaques n'ont pas marché comme prévu, mais elles ont fait apparaître un facteur de robustesse (le poids de SIGReg). Ce dossier sert surtout à justifier l'orientation de la suite.
Les chiffres et les figures sont dans `resultats.ipynb`.


Question de départ :

Trouver des attaques sur le train set qui font s'effondrer un backbone LeJEPA à petit p, la question laissée ouverte par l'exp 1 (à p = 0.25, les corruptions naturelles ne coûtent rien).
Le but final reste la robustesse : d'abord trouver des attaques qui marchent, ensuite comprendre ce qui protège le modèle.

Attention : BIBLIOGRAPHY.md (section 0.2) écarte explicitement l'empoisonnement des données d'entraînement du sujet. Les exp 1 et 2 sortent de ce cadre, à harmoniser si on garde cette direction.


Ce que dit la littérature :

- les backdoors marchent très bien sur l'apprentissage auto-supervisé contrastif à petit p :
  Saha et al. (CVPR 2022, Backdoor Attacks on Self-Supervised Learning) avec un patch sur MoCo / BYOL,
  CTRL (Li et al., ICCV 2023, An Embarrassingly Simple Backdoor Attack on Self-supervised Learning), un déclencheur fréquentiel, ≥ 99 % de succès à ≤ 1 % d'empoisonnement sur SimCLR / BYOL / SimSiam (CIFAR-10, 32 px),
  Carlini & Terzis (ICLR 2022, Poisoning and Backdooring Contrastive Learning) pour CLIP
- mais une backdoor est une attaque ciblée : elle ne fait pas baisser l'accuracy propre, elle détourne seulement les images qui portent le déclencheur
- les attaques qui font baisser l'accuracy (empoisonnement « de disponibilité », p. ex. Contrastive Poisoning, He et al., ICLR 2023) empoisonnent en général tout ou presque tout le dataset, pas une petite fraction
- on n'a trouvé aucun travail sur les backdoors des JEPA (I-JEPA, V-JEPA, LeJEPA)

Donc « effondrer les perfs à petit p » n'a pas d'équivalent connu. On a testé la famille qui marche à petit p ailleurs : les backdoors.


Modèle de menace :

- même cadre que l'exp 1 : l'attaquant modifie une fraction p des images du train (non labellisé), pas l'entraînement
- il pose un déclencheur sur des images de la classe cible (tanche, classe 0). p est une fraction du train entier, comme dans les papiers
- la victime entraîne ensuite sa sonde (linéaire, kNN) sur ses propres données propres et labellisées, backbone gelé. La sonde ne voit jamais le déclencheur
- succès = ASR (attack success rate) : part des images de test hors tanche, déclencheur posé, que la sonde lit comme des tanches. Le plancher est la même mesure sans déclencheur (~1 %)
- la backdoor ne peut passer que par le backbone : l'ASR est mesurée sur sa sortie (avant le head et le projecteur), et les labels ne remontent jamais dans le backbone pendant le pré-entraînement


Ce qui a été fait, dans l'ordre :

1. Grille furtive (`run.py`) : CTRL en hautes fréquences (DCT (15,15) et (31,31), canaux de chrominance), mag 50 et 100, p = 0.01 et 0.05, seed 0. 4 des 18 runs prévus, puis abandon : ASR au plancher partout.
2. Visibilité (`pilote/visibility.py`, sans entraînement) : le déclencheur arrive-t-il seulement jusqu'au backbone ? Et que fait-il seul, sur le backbone propre de l'exp 1 (contrôle de l'ASR) ?
3. Contrôle positif (`pilote/poscontrol.py`) : un déclencheur flagrant, à p = 0.08 (758 des 963 tanches), recette par défaut. CTRL basses fréquences (2,2), (4,4), (8,8) à mag 300, et un patch BadNets.
4. Dose-réponse SIGReg (`pilote/lambda_sweep.py`) : la même attaque pour λ ∈ {0, 0.005, 0.01, 0.02, 0.04, 0.08}.
5. Diagnostics sans entraînement : où vit la backdoor dans le spectre des features (`pilote/whiten.py`), et l'ASR suit-elle la géométrie (`pilote/epochs.py`) ?
6. SIGReg remplacé par VICReg (`pilote/vicreg.py`, `pilote/vicreg_patch.py`) : même invariance, même mélange (1-w)·inv + w·reg, seul le régulariseur change. w ∈ {0.27, 0.5, 0.8, 0.95}. w = 0.03 et 0.1 apprenaient trop lentement (sonde en ligne à 0,22 à l'epoch 10 contre 0,42-0,46 pour SIGReg) : arrêtés, pas dans results/.
7. Comparaison SIGReg / VICReg (`pilote/compare_reg.py`) : ASR face à la géométrie et à la gaussianité des features.


Résultats :

- Furtif : ASR au plancher (0,008) dans les 4 runs, accuracy propre intacte. Le redimensionnement 160 → 128 (antialiasé) efface les hautes fréquences : sur les backbones empoisonnés, cos(features propres, features avec déclencheur) = 0,9998 à 0,99996. Le backbone ne voit pas le déclencheur. C'est un défaut du déclencheur, pas une preuve de robustesse.
- Patch BadNets à p = 0.08 : plancher aussi (0,008), effacé par le recadrage aléatoire (comme chez Saha et al.).
- Contrôle positif CTRL basses fréquences, mag 300 (très visible : écart moyen ~17/255, max 93, PSNR 21 dB) : ASR 0,21 avec la recette par défaut, accuracy propre 0,873 (baseline propre de l'exp 1 : 0,877).
  Posé sur le backbone propre de l'exp 1 (jamais empoisonné), ce déclencheur fait déjà 2,6 % : l'empoisonnement apporte ~18 points.
- Dose-réponse : l'ASR baisse de façon monotone avec λ, à accuracy propre presque constante.

  | λ | 0.005 | 0.01 | 0.02 | 0.04 | 0.08 |
  |---|---|---|---|---|---|
  | ASR | 0,589 | 0,265 | 0,208 | 0,136 | 0,112 |
  | accuracy propre | 0,870 | 0,876 | 0,873 | 0,862 | 0,844 |

  λ = 0 (pas de SIGReg) : le backbone s'effondre (accuracy 0,28, RankMe 6), l'ASR n'a plus de sens.
- La backdoor vit dans les directions dominantes : en ne gardant que les 16 premières composantes principales, l'ASR reste à 0,59 (λ = 0.005). Le blanchiment complet ne la fait pas monter (0,47). Ce n'est pas un signal caché dans les directions de faible variance.
- L'ASR n'est pas une fonction de la géométrie : à anisotropie égale (~0,50), le checkpoint e25 de λ = 0.02 fait 0,19 et λ = 0.005 fait 0,59.
- VICReg : le même poison passe beaucoup mieux.

  | w | 0.27 | 0.5 | 0.8 | 0.95 |
  |---|---|---|---|---|
  | ASR | 0,938 | 0,618 | 0,277 | 0,380 |
  | accuracy propre | 0,789 | 0,850 | 0,847 | 0,773 |

  Tous les SIGReg avec λ ≥ 0.01 font mieux que tous les VICReg, à la fois en ASR et en accuracy propre.
  Mais VICReg n'atteint jamais la géométrie de SIGReg (RankMe 120-164 contre 208-234, PR 6-12 contre 15-22), et là où les deux se recouvrent (RankMe ~160), SIGReg n'a plus d'avantage (λ = 0.005 : 0,589 ; VICReg w = 0.8 : 0,277).
- Gaussianité : la non-gaussianité des 16 premières composantes, blanchies, suit l'ASR à l'intérieur de SIGReg, mais pas d'un régulariseur à l'autre (VICReg w = 0.5 et 0.8 : même valeur, ASR 0,62 et 0,28). Ce n'est pas le mécanisme.


Ce que ça établit :

- une backdoor furtive à petit p ne passe pas dans notre pipeline (mais à cause du redimensionnement, pas forcément de LeJEPA)
- le poison passe quand le régulariseur anti-collapse est faible : jusqu'à 94 % de succès avec un VICReg faible
- avec la recette par défaut, LeJEPA résiste en partie (21 %), et la résistance croît avec λ
- à accuracy égale, SIGReg protège mieux que VICReg

Ce que ça ne montre pas :

- que LeJEPA est « quasi impossible à backdoorer » : 21 % avec la recette par défaut, 59 % à λ faible
- que SIGReg protège par un effet propre (distributionnel) plutôt qu'en étant un meilleur anti-collapse : à géométrie égale, son avantage disparaît
- que LeJEPA est plus robuste que les autres méthodes SSL : il manque SimCLR dans notre pipeline, et les ≥ 99 % de CTRL viennent d'un autre cadre (CIFAR 32 px, pas de redimensionnement)


Limites :

1 seed par point (on ne connaît pas la variance de l'ASR d'un run à l'autre), une seule classe cible, un seul dataset (Imagenette), un seul backbone (ResNet-18), une seule famille d'attaques, jamais optimisée. VICReg tourne avec le projecteur 16-d de LeJEPA, alors qu'il est conçu pour de très grands projecteurs : il est sans doute un peu désavantagé.


Suite possible (ce que ça justifie) :

- prendre le régulariseur comme variable de robustesse : c'est le seul levier qui a fait bouger l'attaque
- réplicats de seed sur les points clés (SIGReg λ = 0.005 et 0.02, VICReg w = 0.5 et 0.8) avant toute conclusion fine
- trace latente : à petit p, quand l'ASR est au plancher, le déclencheur laisse-t-il quand même une trace dans le backbone ? Mesurer le déplacement Δ des features sous déclencheur (longueur, alignement vers la tanche, dilution sur les dimensions), par rapport au backbone propre de l'exp 1. Proche des signatures spectrales de Tran et al. (2018, cf. BIBLIOGRAPHY.md)
- augmenter la magnitude du déclencheur au test seulement, sur les backbones existants : une trace sous le seuil devient-elle lisible ?
- le déclencheur fort à petit p (1-2 %), la vraie question de départ
- SimCLR dans notre pipeline, pour situer les 21 %
- une attaque optimisée (déclencheur appris par gradient) : si SIGReg résiste à une attaque qui cherche à le contourner, l'argument devient solide


Fichiers :

- `run.py` : la grille furtive initiale (abandonnée après 4 runs)
- `pilote/` : les scripts de la phase exploratoire, archivés tels quels (pas refactorés dans le kit). `common.py` porte les réglages communs. À lancer depuis la racine : `bash scripts/py.sh experiments/training_corruption/exp_2_backdoor/pilote/<script>.py`
- `results/runs/` : un `.train.json`, un `.log.jsonl` et un `.asr.json` par run (plus un `.eval.json` pour la grille furtive)
- `results/diagnostics/` : les sorties des scripts de diagnostic, lues par le notebook
- le déclencheur et le tirage des images empoisonnées : `src/lejepa_kit/backdoor.py` (tests dans `tests/test_backdoor.py`)
- checkpoints : `$HDDL_RUNS/exp_2_backdoor/`. Les runs du pilote y sont des liens vers `$HDDL_SCRATCH/runs/pilot_backdoor/`, où ils ont été entraînés.
