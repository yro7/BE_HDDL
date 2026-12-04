# Démo : une image abîmée, six modèles

Page en ligne : [huggingface.co/spaces/Ykuzaa/ssl-robustesse-corruptions](https://huggingface.co/spaces/Ykuzaa/ssl-robustesse-corruptions)

On choisit une photo du test d'Imagenette, une des 19 corruptions et une sévérité. La page montre ce que reconnaissent les 6 modèles (MAE, I-JEPA, LeJEPA, entraînés sur images propres ou sur bruit gaussien de sévérité 5), puis la courbe de précision de ces modèles sur tout le test pour cette corruption.

Tout est calculé à l'avance : la page est un Space statique (gratuit, sans modèle à charger).
- les images abîmées sont exactement celles du test corrompu du projet (`corrupt.one`, même seed que `corrupt.test_set`)
- les réponses viennent des vrais modèles, évalués comme dans le projet : backbone gelé, sonde linéaire refaite sur le train propre avec la recette d'`evaluate`
- la courbe vient des JSON d'évaluation de `experiments/` (moyenne des 2 seeds)


## Fichiers

| Fichier | Rôle |
|---|---|
| `site/index.html` | la page (HTML + JS, sans dépendance) |
| `site/README.md` | la fiche du Space Hugging Face |
| `stats.py` | `site/stats.json` : précision des 6 modèles par corruption et sévérité, lue dans les JSON (pas de GPU) |
| `export.py` | `site/images/`, `site/gallery.json`, `site/predictions/` : les images et les réponses des modèles (GPU, checkpoints) |

`images/`, `predictions/` et `gallery.json` ne sont pas dans git, seulement sur le Space.


## Mettre à jour le Space

Sur chaque machine qui a des checkpoints (LeJEPA chez Marin, I-JEPA et MAE chez Mehdi), depuis la racine du dépôt :
```bash
git fetch && git switch demo && git pull
bash demo/publish.sh
```
Le script lance `export.py` (images et réponses des modèles trouvés, les autres sont sautés), se connecte à Hugging Face (token de type Write, demandé la première fois) et envoie `demo/site/` au Space en pull request.
Le propriétaire du Space la valide ensuite dans l'onglet Community du Space.

`export.py` affiche pour chaque modèle la précision de la sonde sur le test propre à côté de celle du JSON : elles doivent être proches.
Un checkpoint qui a changé de place : `bash scripts/py.sh demo/export.py --ckpt lejepa_propre=/chemin/model.pt`, puis relancer `publish.sh`.

Tester en local : `python -m http.server -d demo/site 8000`, puis ouvrir http://localhost:8000.
Tant que `gallery.json` n'est pas là, la page affiche « démo en préparation ».
