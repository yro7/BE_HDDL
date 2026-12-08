# `noise_impact_on_embeddings` : invariance géométrique aux corruptions (Synthèse)

## Question

Les expériences précédentes évaluent la robustesse à travers la précision d'une sonde linéaire. Géométriquement, un backbone qui ignore une corruption envoie l'image propre `x` et sa version corrompue `c(x)` au même endroit dans l'espace latent. Cette stabilité des embeddings suffit-elle à expliquer le classement de robustesse des 5 modèles ?


## Protocole (sans réentraînement)

`run.py` relit sur CPU **58 runs** issus de [`train_and_evaluate_on_corruptions`](../train_and_evaluate_on_corruptions) (les 5 modèles sur train propre ou à `p = 1`, sévérité 5) et de [`sigreg_and_robustness`](../sigreg_and_robustness) (les 8 runs λ) via `src/ssl_kit/invariance.py` :
- **Depuis les `eval.json` (tous les runs, 2 seeds)** : le cosinus moyen `cos(f(x), f(c(x)))` entre une image propre et sa version corrompue (`invariance`), ainsi que son **plancher** d'anisotropie `cos(f(x), f(y))` entre deux images propres indépendantes (`invariance_floor`).
  - **Cosinus normalisé** : `(cos − plancher) / (1 − plancher)` (`0` = aussi éloignés que deux images sans rapport, `1` = représentations identiques).
- **Depuis les caches de features (diagnostics complémentaires)** :
  - **Cosinus centré** : calculé après soustraction de la moyenne du train propre (ramène naturellement le plancher à `0` pour tous les modèles) ;
  - **ACP des centres de classe** : projection de 1 000 images de test (propres et corrompues) sur le plan principal des 10 centroïdes de classes appris sur le train propre.


## Résultats

Modèles entraînés sur images propres, évalués sous bruit gaussien de sévérité 5 (moyenne de 2 seeds ; `*` = seed 0 sur cache de features) :

| modèle | cos brut | plancher `cos(x, y)` | cos normalisé | cos centré | rétention |
|---|---|---|---|---|---|
| LeJEPA | 0,52 | 0,36 | 0,24 | 0,25 | 0,29 |
| I-JEPA | 0,70 | 0,45 | 0,46 | 0,41* | 0,30 |
| MAE | 0,72 | 0,80 | −0,42 | 0,19* | 0,14 |
| I-JEPA cible pixels | 0,88 | 0,74 | 0,55 | 0,46 | 0,27 |
| MAE cible latente | 0,74 | 0,71 | 0,10 | 0,23* | 0,11 |

- **Le cosinus brut trompe.** En raison d'une forte direction moyenne commune aux tokens du ViT, deux images sans rapport ont déjà un cosinus de 0,80 chez le MAE (contre 0,36 sur le ResNet de LeJEPA). Sous bruit gaussien sév. 5, l'image bruitée chez le MAE (`0,72`) tombe plus loin de son original que deux images propres quelconques (`0,80`).
- **Une fois corrigé du plancher, l'invariance prédit le classement de rétention.** Sur les **95 conditions de test** (19 corruptions × 5 sévérités), la corrélation des rangs de Spearman entre invariance et rétention des 5 modèles vaut :
  - **cosinus normalisé** : `ρ` moyen **+0,75**, positif dans **99 % des cas** ;
  - **cosinus brut** : `ρ` moyen **+0,26** (et −0,30 sur les bruits, où il inverse le classement) ;
  - **cosinus centré** (seed 0, 20 conditions) : `ρ` moyen **+0,77**, confirmant le classement `LeJEPA > I-JEPA > MAE`.
- **Effet de l'entraînement bruité.** Entraîner sur un bruit augmente conjointement l'invariance normalisée et la rétention pour les 5 modèles (LeJEPA sous bruit gaussien : `0,24 → 0,78` en cos normalisé et `0,29 → 0,95` en rétention).
- **Déplacement global vs mélange des classes (ACP).** Sous bruit gaussien sév. 5 chez LeJEPA, les classes se recouvrent partiellement (`tench` : 86 % → 12 % au bon centroïde), alors qu'elles restent bien séparées sous contraste fort (slide 27 en annexe). Chez les 4 ViT, le contraste écrase toutes les classes dès la sévérité 3.

**Limites :**
- 2 seeds pour l'analyse principale sur `eval.json` ;
- les diagnostics secondaires sur caches de features (`cos centré`, `ACP`) portent sur la `seed 0` pour `ijepa`, `mae` et `mae_latent` ([embeddings archivés sur Hugging Face](https://huggingface.co/datasets/Ykuzaa/be-hddl-embeddings), vérifiés à `1e-7` près contre leurs `eval.json`) ;
- le cosinus normalisé combine dérive globale du nuage et dispersion intra-classe, ce qui peut lui donner des valeurs négatives lorsque tout le nuage corrompu se translate (ex. contraste fort sur les ViT).

Les figures et vérifications de l'oral (slide 20, et ACP de LeJEPA en annexe slide 27) sont reproduites par [oral/oral.ipynb](../../oral/oral.ipynb), et le détail complet par [resultats.ipynb](resultats.ipynb).


## Relancer (CPU, ~1 min)

```bash
bash scripts/py.sh experiments/noise_impact_on_embeddings/run.py           # génère results/runs/ et results/pca/
bash scripts/py.sh experiments/noise_impact_on_embeddings/run.py --force   # recalcule tout
```
