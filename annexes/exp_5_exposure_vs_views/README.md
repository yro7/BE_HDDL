# `exp_5_exposure_vs_views` : voir la corruption, ou des vues qui en diffèrent ? (Piste 3, annexe)

## Question

Sans ColorJitter, LeJEPA perd sa robustesse au contraste ([`color_jitter_and_robustness`](../../experiments/color_jitter_and_robustness)). Deux lectures restent possibles :

- **voir la corruption suffit** : le jitter ne ferait que montrer des images peu contrastées à l'encodeur ;
- **il faut des vues qui en diffèrent** : le jitter tire un contraste différent pour chaque vue d'une même image, et la loss d'invariance force ces vues à avoir le même embedding.

Le train corrompu de la piste 1 sépare les deux. La corruption y est figée : appliquée une fois à l'image avant le tirage des vues, elle est partagée par toutes les vues de cette image. L'encodeur la voit, mais aucune paire de vues ne diffère par elle. Sans jitter, ce run ne garde donc que l'exposition.


## Protocole

La case manquante d'un tableau 2 × 2, {avec, sans ColorJitter} × {train propre, contraste figé}. Les trois autres cases existent déjà :

| | train propre | contraste figé |
|---|---|---|
| avec jitter | `train_and_evaluate_on_corruptions`, `lejepa/p0_s<seed>` | `train_and_evaluate_on_corruptions`, `lejepa/contrast_sev5_p0.5_s<seed>` |
| sans jitter | `color_jitter_and_robustness`, `lejepa_nojitter/p0_s<seed>` | **ici**, `lejepa_nojitter/contrast_sev5_p0.5_s<seed>` |

- **Recette** : celle de LeJEPA dans [`train_and_evaluate_on_corruptions`](../../experiments/train_and_evaluate_on_corruptions) (ResNet-18, Imagenette 128 px, 200 epochs, `λ = 0,02`, 2 seeds), avec `p_jitter = 0` au lieu de 0,8.
- **Train** : la moitié des images reçoit le contraste ImageNet-C de sévérité 5. Ce sont les mêmes images que dans la case avec jitter (`corrupt.draw`, graine 0), et seul `p_jitter` change.
- **Pourquoi p = 0,5 plutôt que p = 1** : il reste des images propres, ce qui garde pertinente la sonde apprise sur le train propre. À p = 1 avec jitter, la précision propre tombe à 42 % : l'encodeur n'a jamais vu de contraste normal.
- **Évaluation** : l'évaluation commune, avec une sonde linéaire sur le train propre, puis le test propre et 19 corruptions × 5 sévérités. Elle inclut le cosinus entre l'embedding d'une image propre et celui de sa version corrompue.

Les deux runs ont d'abord été faits comme pilote, avec le même code lancé hors du dépôt, puis repris tels quels. Le chemin de checkpoint inscrit dans leurs `eval.json` est donc celui du pilote (`$HDDL_RUNS/nojitter_frozen/`). Le `train.json` de la seed 0 indique `9dd7bef` « dirty » : seuls des README d'expériences étaient alors modifiés.


## Résultats

Rétention = (précision corrompue − 10 %) ÷ (précision propre − 10 %) du même modèle, 10 % étant le hasard sur 10 classes, avec la sonde linéaire, comme dans [`color_jitter_and_robustness`](../../experiments/color_jitter_and_robustness). Elle est moyennée sur les sévérités 1 à 5, sauf mention contraire.

Le cosinus normalisé vaut (cos − plancher) ÷ (1 − plancher), où le plancher est le cosinus entre deux images sans rapport. Il vaut 1 si l'embedding ne bouge pas, et 0 si l'image corrompue est aussi loin de sa version propre qu'une image quelconque.

Chaque case donne la moyenne des 2 seeds, puis la seed 0 et la seed 1. Le tableau est produit par `table.py`.

| | jitter, train propre | jitter, contraste figé | sans jitter, train propre | sans jitter, contraste figé |
|---|---|---|---|---|
| précision propre (%) | 87,4 (87,7 · 87,1) | 83,9 (84,5 · 83,3) | 83,5 (83,6 · 83,5) | 68,0 (67,9 · 68,0) |
| rétention au contraste (%) | 94,8 (94,0 · 95,6) | 95,0 (94,4 · 95,6) | 33,0 (32,6 · 33,4) | 21,4 (20,3 · 22,5) |
| rétention au contraste, sévérité 5 (%) | 84,0 (81,1 · 87,0) | 87,2 (84,5 · 89,9) | 4,8 (5,2 · 4,4) | 5,1 (5,0 · 5,1) |
| précision au contraste, sévérité 5 (%) | 75,0 (73,0 · 77,1) | 74,4 (73,0 · 75,9) | 13,5 (13,9 · 13,2) | 12,9 (12,9 · 12,9) |
| cosinus normalisé, contraste sévérité 5 | 0,81 (0,79 · 0,84) | 0,27 (0,24 · 0,29) | 0,00 (−0,03 · 0,02) | −0,47 (−0,51 · −0,42) |
| rétention au brouillard (%) | 76,1 (74,6 · 77,5) | 77,2 (74,5 · 79,9) | 41,3 (38,7 · 43,9) | 24,7 (23,5 · 25,9) |

- **Voir le contraste ne protège pas.** Sans jitter, entraîner sur le contraste figé laisse la précision au contraste de sévérité 5 au niveau du hasard (12,9 % contre 13,5 %), alors que la moitié du train est à ce contraste exact. La rétention moyenne baisse même, de 33 à 21 %.
- **L'encodeur sépare les images délavées.** Le cosinus normalisé devient négatif (−0,47) : une image délavée est plus loin de sa version propre que deux images sans rapport. Sans vues qui diffèrent par le contraste, il code le niveau de contraste comme une caractéristique à part entière.
- **Ça coûte en précision propre** : 83,5 → 68,0 %, contre 87,4 → 83,9 % avec jitter.
- **Avec jitter, la même exposition ne change presque rien** (94,8 → 95,0 % de rétention).
- Sur la nouvelle case, les deux seeds s'écartent de 2,4 points au plus.

**Conclusion.** Pour LeJEPA, la robustesse au contraste ne vient pas du fait d'avoir vu des images peu contrastées. Elle vient de vues d'une même image qui diffèrent par la couleur, et que la loss d'invariance force à se rejoindre. Sans ces paires, l'exposition n'aide pas et coûte de la précision propre.

La figure et les chiffres de l'oral (annexe, slide 35) sont reproduits par [oral/oral.ipynb](../../oral/oral.ipynb).


## Limites

- **La corruption par vue est jouée par le ColorJitter.** Il change aussi la luminosité, la saturation et la teinte, et son facteur de contraste ne descend pas sous 0,2, contre 0,05 à la sévérité 5. Le vrai contrôle serait le contraste ImageNet-C appliqué vue par vue, sans jitter. Ce run n'est pas fait.
- **La sonde est apprise sur le train propre.** On ne sait pas si une sonde apprise sur le train corrompu lirait mieux les images délavées.
- **Une seule corruption est testée, le contraste.** Avec jitter, le bruit figé fait au contraire beaucoup gagner (piste 1), alors que les vues partagent aussi la même réalisation du bruit. Le flou appliqué à la moitié des vues pourrait créer des paires implicites, mais ce n'est pas testé.
- 2 seeds, un seul dataset, une seule sévérité et une seule part du train (sévérité 5, p = 0,5).
- Avec jitter, le cosinus normalisé chute (0,81 → 0,27) sans que la rétention baisse : ce cosinus ne mesure pas à lui seul l'invariance utile au classement.


## Relancer

```bash
bash scripts/py.sh annexes/exp_5_exposure_vs_views/run.py --seed 0 1   # 2 runs (~10 min / run sur L40S)
bash scripts/py.sh annexes/exp_5_exposure_vs_views/table.py           # le tableau ci-dessus
```
