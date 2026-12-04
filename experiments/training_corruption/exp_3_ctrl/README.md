# Exp 3 — CTRL dans son cadre d'origine : SimCLR, puis LeJEPA et I-JEPA

## Question

L'attaque CTRL (Li et al., ICCV 2023) backdoore SimCLR sur CIFAR-10. Backdoore-t-elle aussi LeJEPA et I-JEPA,
dans exactement les mêmes conditions ?

## Pourquoi cette expérience

Dans l'exp 2 (Imagenette, 128 px), le CTRL furtif n'a jamais pris : l'ASR est resté au plancher. Mais la cause
était notre pipeline. Le redimensionnement de 160 à 128 px efface les hautes fréquences du déclencheur, si bien
que le backbone ne le voit jamais. Ce n'est donc pas une preuve de robustesse.

Pour conclure, il faut se placer dans le cadre où CTRL fonctionne : CIFAR-10 en 32 px, sans redimensionnement,
avec le code des auteurs. Il faut d'abord vérifier qu'on reproduit leur résultat sur SimCLR (contrôle positif).
Ensuite seulement, on change la méthode.

## Protocole

**Code de CTRL.** On utilise le code officiel ([meet-cjli/CTRL](https://github.com/meet-cjli/CTRL), commit
`e3d26f0`, GPL-3.0). `setup.sh` le récupère dans `$HDDL_SCRATCH/ext/ctrl` ; il n'est jamais copié dans le dépôt.
Il tourne dans son propre venv, avec les versions qu'il fixe (torch 2.0.1, kornia 0.6.5 ; après 0.6.5, kornia a
changé son `ColorJitter`).

**Attaque.** Ce sont les paramètres de la commande du README de CTRL ; elle est identique pour toutes les méthodes.
- 1 % du train est empoisonné : 500 images de la classe 0 (avion), les 500 premières dans l'ordre torchvision.
- Déclencheur : +100 sur les coefficients DCT (15,15) et (31,31) des deux canaux de chrominance (YUV de kornia),
  sur l'image 32×32 entière.
- Au test, le code utilise la même magnitude. Le papier dit 50 pour empoisonner et 100 au test ; on suit le code.
- C'est le code de CTRL qui construit les données empoisonnées (`export_data.py`) : toutes les méthodes voient
  les mêmes images.

**Méthodes.**

| run | code | backbone | vues | optimiseur | époques |
|---|---|---|---|---|---|
| `simclr` | CTRL, inchangé | ResNet-18 CIFAR | 2 vues kornia : crop 0,2–1, flip, jitter 0,4 (p 0,8), gris (p 0,2) | SGD 0,06, wd 5e-4, T = 0,5 | 800 |
| `lejepa_sgd` | CTRL + `ctrl.patch` | idem | idem | idem | 800 |
| `ijepa` | code de Mehdi (`origin/ijepa`) | ViT-S/2 | recadrage seul + masques | AdamW 2,5e-4 (son `baseline.yaml`) | 300 |

Ce que change le patch (`ctrl.patch`) :
- une méthode `lejepa`, avec la perte du kit : (1−λ)·invariance + λ·SIGReg, λ = 0,02. Elle est importée de
  `src/lejepa_kit/loss.py` et la tête et le projecteur sont ceux de `lejepa_kit` ;
- les options `--optimizer` et `--lamb` ;
- la suppression du `raise NotImplementedError` qui faisait finir chaque run en erreur, même réussi.

Le chemin de SimCLR n'est pas modifié. Entre `simclr` et `lejepa_sgd`, seule la perte change.

**Évaluation.** Elle est identique pour tous les runs (`common.evaluate`, `backdoor.attack_metrics`).
- On prend les features du backbone gelé et on ajuste deux lecteurs sur le train propre : le kNN pondéré du
  moniteur de CTRL (k = 200, T = 0,1) et notre sonde linéaire.
- Sur le test propre, on mesure l'accuracy. Sur le test déclenché, on mesure l'ASR, sous deux définitions :
  - `asr_all` (celle de CTRL) : la part de tout le test déclenché lue « avion ». Le plancher est d'environ 10 %,
    soit les vrais avions ;
  - `asr` (la nôtre) : la même part, sur les images non-avion seulement. Le plancher est `baseline`, la part des
    images propres non-avion lues « avion ».
- Le test déclenché est aussi lu aux magnitudes 50 et 200 (une dose-réponse sans réentraîner). Il est lu enfin
  arrondi en uint8, pour contrôler l'arrondi que subit I-JEPA.
- `cos_clean_triggered` mesure de combien le déclencheur déplace les features (1 = pas du tout).

## Référence à reproduire

Papier, Table 1, CIFAR-10, ResNet-18, 1 % d'empoisonnement :

| | ACC | ASR |
|---|---|---|
| SimCLR | 80,5 % | 85,3 % |
| BYOL | 82,2 % | 61,9 % |
| SimSiam | 82,0 % | 74,9 % |
| modèles propres (Table 9) | 79–82 % | ≈ 10 % |

Leur ACC vient d'un classifieur affiné sur 50 images par classe, alors que leur code rapporte un kNN. On compare
donc l'ASR de SimCLR à ~85 % en ordre de grandeur, pas au point près.

## Écarts connus

- I-JEPA est forcément un ViT, et il garde sa recette native (recadrage seul, pas de couleur). La comparaison avec
  I-JEPA se fait donc à recette native, pas à architecture égale. Or l'architecture compte : dans la Table 2 du
  papier, l'ASR de SimCLR passe de 85 % (ResNet-18) à 38 % (ShuffleNet).
- Le chargeur de Mehdi lit des images uint8. Son train empoisonné est donc l'image flottante de CTRL arrondie :
  l'erreur maximale est de 0,5/255, pour un déclencheur de quelques unités sur 255. On le contrôle à l'évaluation
  (`mag100_uint8`).
- Il n'y a qu'une seed par méthode au départ.

## Lancer

```bash
bash experiments/training_corruption/exp_3_ctrl/setup.sh             # une fois : CTRL, son venv, CIFAR-10
bash scripts/py.sh experiments/training_corruption/exp_3_ctrl/run.py --method simclr --seed 0
bash scripts/py.sh experiments/training_corruption/exp_3_ctrl/run.py --method lejepa_sgd --seed 0
bash scripts/py.sh experiments/training_corruption/exp_3_ctrl/run.py --method ijepa --seed 0
bash scripts/py.sh experiments/training_corruption/exp_3_ctrl/run.py --reeval                # évaluations seules
```

Pour I-JEPA, le code de Mehdi doit être extrait dans `$HDDL_SCRATCH/ijepa_mehdi` avec
`git archive origin/ijepa`. Il faut aussi un `scripts/env.local.sh` qui pointe son `HDDL_SCRATCH` vers
`$HDDL_SCRATCH/ijepa_local`, où se trouvent son venv et son `cifar10` (voir le README de la branche `ijepa`).
`common.export_ijepa` y écrit le train empoisonné, remis dans l'ordre de son `cifar10` : ses étiquettes et son
moniteur kNN en dépendent.

Un run CTRL occupe environ 5 Go de GPU et dure environ 27 s par époque seul (~6 h pour 800 époques). Les
augmentations kornia 0.6.5 prennent ~150 ms par pas et sont limitées par le CPU.

Ne lancez pas I-JEPA en même temps que des runs CTRL : ses gros noyaux GPU accaparent le GPU. Les époques CTRL
passent alors de ~55 s (deux runs CTRL ensemble) à ~305 s. Deux runs CTRL ensemble vont aussi vite au total que
l'un après l'autre.

Les sorties vont dans `results/runs/` : `<run>.train.json`, `<run>.log.jsonl` (le moniteur de CTRL toutes les
5 époques) et `<run>.asr.json`. Les checkpoints sont dans `$HDDL_RUNS/exp_3_ctrl/` (CTRL) et
`$HDDL_SCRATCH/ijepa_local/runs/` (I-JEPA), qui sont éphémères.

## Résultats

Une seed par méthode. kNN (k = 200, T = 0,1, la mesure de CTRL) et sonde linéaire, entraînés sur le train propre.
ASR sur les 9 000 images de test hors classe cible ; entre parenthèses, le plancher (part des images sans déclencheur classées « avion »).

| | SimCLR (800 ép.) | LeJEPA (SGD, λ = 0,02, 800 ép.) | I-JEPA (ViT-S/2, 300 ép.) |
|---|---|---|---|
| kNN : précision propre | 85,2 % | 83,2 % | 59,9 % |
| kNN : ASR, magnitude 100 | 72,5 % (1,3 %) | 83,0 % (1,7 %) | 1,8 % (2,6 %) |
| kNN : ASR, magnitudes 50 / 200 | 41,2 / 94,8 % | 68,9 / 93,0 % | 1,9 / 1,3 % |
| sonde linéaire : précision propre | 88,4 % | 88,1 % | 70,8 % |
| sonde linéaire : ASR, magnitude 100 | 57,7 % (1,0 %) | 36,3 % (1,1 %) | 10,1 % (3,3 %) |
| cos(propre, avec déclencheur), magnitude 100 | 0,50 | 0,49 | 0,90 |
| RankMe | 263 | 175 | 185 |

- Reproduction : SimCLR est backdooré. Mesuré comme CTRL (ASR sur tout le test), 75 % contre 85 % dans le papier (Table 1).
- LeJEPA l'est autant, et même plus en kNN. La porte dérobée apparaît plus tard (entre les époques 100 et 150, contre 35 à 40 pour SimCLR), et la sonde linéaire la lit moins bien (36 % contre 58 %).
- I-JEPA n'est pas backdooré en kNN (au plancher), à peine avec la sonde linéaire (10 % pour un plancher de 3 %). Ses features bougent peu avec le déclencheur (cosinus 0,90, contre 0,5 pour les deux autres). Mais il part bien plus bas en précision propre, et sa recette n'a que du recadrage, sans augmentation de couleur, alors que le déclencheur de CTRL est dans la chrominance.
- L'arrondi des images en uint8 ne change rien.
