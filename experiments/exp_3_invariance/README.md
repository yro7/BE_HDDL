Expérience 3 :

À quel point chaque modèle ignore-t-il la corruption ? Une image propre et la même image corrompue : leurs embeddings sont-ils proches, et les images corrompues d'une classe restent-elles dans la région de leur classe ?


Question :

Les exp 1 et 2 mesurent la robustesse par la précision d'une sonde. Celle-ci ne dit pas ce que la corruption fait à l'embedding. Un modèle qui ignore la corruption envoie l'image propre et l'image corrompue au même endroit. Est-ce ce qui distingue les modèles robustes ?


Ce qu'on fait : rien n'est entraîné ni extrait. `run.py` relit 58 runs : les 5 modèles de l'exp 1, entraînés propre ou sur une corruption (sévérité 5, p = 1), et les 8 runs λ de l'exp 2.
- Depuis leur `eval.json` (tous les runs) : le cos moyen entre l'embedding d'une image propre et celui de la même image corrompue (`invariance`), et son plancher, le cos entre deux images propres sans rapport (`invariance_floor`).
- Depuis les features que leur évaluation a mises en cache (quand elles sont sur la machine) : cos centré, image retrouvée, centre de classe, et une ACP.

Le calcul est dans `src/ssl_kit/invariance.py`.

- **cos normalisé** = (cos − plancher) / (1 − plancher) : 0 = aussi loin que deux images sans rapport, 1 = identiques. Le cos brut ne compare pas les modèles, car tous les embeddings partagent une direction. Deux images sans rapport ont déjà un cos de 0,36 sur le ResNet de LeJEPA et de 0,80 sur le ViT du MAE.
- **cos centré** : la moyenne du train propre est retirée avant le cosinus. Le plancher tombe alors à 0 sur tous les modèles.
- **ACP des centres de classe** : 2 axes ajustés sur les 10 centres de classe du train propre, et 1000 images de test projetées dessus, propres et corrompues. Une ACP des images elles-mêmes suit des images atypiques et mélange les classes.


Résultats (moyenne de 2 seeds ; rétention = précision de la sonde linéaire, corrompue ÷ propre). Bruit gaussien de sévérité 5, modèles entraînés propre :

| modèle | cos brut | plancher | cos normalisé | cos centré | rétention |
|---|---|---|---|---|---|
| LeJEPA | 0,52 | 0,36 | 0,24 | 0,25 | 0,37 |
| I-JEPA | 0,70 | 0,45 | 0,46 | 0,41* | 0,40 |
| MAE | 0,72 | 0,80 | −0,42 | 0,19* | 0,27 |
| I-JEPA cible pixels | 0,88 | 0,74 | 0,55 | 0,46 | 0,38 |
| MAE cible latente | 0,74 | 0,71 | 0,10 | 0,23* | 0,24 |

\* seed 0 seule : ces features viennent de la machine de Mehdi (voir Limites).

- **Le cos brut trompe.** Il classe le MAE au-dessus de LeJEPA. Or, chez le MAE, l'image bruitée est plus loin de sa version propre (0,72) que deux images sans rapport ne le sont l'une de l'autre (0,80).
- **Corrigé, le cos classe les modèles comme la rétention.** On compare le classement des 5 modèles par cos et par rétention (Spearman), pour chacun des 95 cas (19 corruptions × 5 sévérités).
  - Cos normalisé : ρ moyen +0,75, positif dans 99 % des cas.
  - Cos brut : +0,27, et −0,28 sur les 4 bruits, où il classe à l'envers.
  - Cos centré, sur features (seed 0, 4 corruptions × 5 sévérités) : +0,81, positif dans les 20 cas. Sur ces 20 cas, le normalisé fait +0,75. Deux corrections différentes donnent le même classement, LeJEPA > I-JEPA > MAE.
- **Entraîner sur un bruit rend invariant à ce bruit.** Invariance et rétention montent ensemble pour les 5 modèles (LeJEPA, bruit gaussien : 0,24 → 0,78 et 0,37 → 0,96). Ce n'est pas vrai pour le brouillard et le contraste. Entraîné sur le contraste, I-JEPA gagne 28 points de rétention en s'éloignant encore de ses images propres.
- **λ ne change pas le mécanisme.** Le cos normalisé bouge de 0,1 au plus, dans le même sens que la rétention.
- **Où tombent les images corrompues (ACP, LeJEPA, bruit gaussien).** À la sévérité 1, les images bruitées restent dans leur classe. À la sévérité 5, tench et church bruitées se rejoignent en un même amas : 12 % et 50 % des images au bon centre de classe, contre 86 % et 93 % propres.
- **Les 4 ViT perdent leurs classes plus tôt.** Au contraste, dès la sévérité 3, toutes leurs classes s'écrasent au même endroit : tench et church sont à 0 à 7 %, quand LeJEPA en garde 85 % et 89 %.
- **Chez les 4 ViT, le bruit déplace surtout le nuage d'un bloc.** Après avoir ramené le nuage bruité sur sa moyenne, le cos vaut 0,57 à 0,80, contre 0,19 à 0,46 sans ce recentrage (bruit gaussien, sévérité 5). Chez LeJEPA, l'écart est faible : 0,35 contre 0,25.
  - Le MAE vaut −0,42 en normalisé mais +0,19 en centré. Son cos brut passe sous le plancher surtout parce que tout son nuage bouge.
  - Ce déplacement compte quand même : le cos recentré classe moins bien les modèles que le centré (ρ = +0,54). La sonde, entraînée sur le nuage propre, le paie aussi.

Conclusion : le modèle le plus robuste est celui dont l'embedding bouge le moins sous la corruption, à condition de mesurer ce mouvement sans la direction que partagent tous les embeddings. Le cos brut, lui, ne le voit pas. Le détail est dans le bilan de `resultats.ipynb`.

Limites :
- 2 seeds.
- Mesures sur features d'I-JEPA, du MAE et du MAE cible latente : seed 0 seule.
  - Elles couvrent leurs runs entraînés propre, plus I-JEPA et le MAE entraînés sur le bruit gaussien.
  - Mehdi les a calculées sur sa machine ([dataset](https://huggingface.co/datasets/Ykuzaa/be-hddl-embeddings), 110 fichiers).
  - Son split Imagenette a les mêmes effectifs par classe que le nôtre, mais un autre ordre des lignes (sans ses images, on ne peut pas vérifier que ce sont les mêmes). Ses labels sont donc copiés à côté des features (`imagenette_{train,test}_y.npy`), et `FeatureCache.labels` les prend à la place des nôtres.
  - Vérifié avant de les copier : cos et plancher recalculés égaux à son `eval.json` à 1e-7 près, et kNN identique avec ses labels.
- Le cos normalisé mêle le déplacement de tout le nuage et le brouillage image par image. Au contraste de sévérité 5, il passe sous 0 pour les 4 ViT alors que le cos centré reste positif. Chez I-JEPA cible pixels, par exemple, il vaut −0,79 contre +0,34.

Les figures et les chiffres de l'oral (slide 16, et l'ACP de LeJEPA en annexe, slide 24) sont refaits par `oral/oral.ipynb`.


Relancer (CPU, sans GPU, environ 1 min) :

```bash
bash scripts/py.sh experiments/exp_3_invariance/run.py           # results/runs/ et results/pca/
bash scripts/py.sh experiments/exp_3_invariance/run.py --force   # tout recalculer
```

Puis `resultats.ipynb` pour les figures (`results/figures/`) et le bilan.
