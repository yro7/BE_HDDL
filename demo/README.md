---
title: Une image abîmée, six modèles
emoji: 🖼️
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
pinned: false
license: cc-by-nc-4.0
short_description: MAE, I-JEPA et LeJEPA face à des images corrompues
---

# Une image abîmée, six modèles

Démo du projet IMG1 « What makes a neural network robust to corrupted images? » ([github.com/yro7/BE_HDDL](https://github.com/yro7/BE_HDDL)).

On choisit une image du test d'Imagenette, une des 19 corruptions de Hendrycks & Dietterich et une sévérité, et on voit ce que reconnaissent 6 modèles :
MAE, I-JEPA et LeJEPA, chacun entraîné sur images propres et sur images couvertes de bruit gaussien (sévérité 5, tout le train).
Chaque modèle est évalué comme dans le projet : backbone gelé, sonde linéaire entraînée sur le train propre.
L'image abîmée est exactement celle du test corrompu du projet (même fonction, même seed).

Tourne sur le CPU gratuit d'un Space : un peu moins d'une seconde par image.


## Fichiers

| Fichier | Rôle |
|---|---|
| `app.py` | l'interface (Gradio) |
| `export.py` | à lancer une fois sur la machine des checkpoints : 6 modèles + leur sonde dans `models/`, galerie dans `images/` |
| `requirements.txt` | dépendances du Space (torch CPU) |
| `models/` | les 6 modèles exportés, pas dans git (environ 900 Mo), envoyés seulement au Space |


## Mettre la démo en ligne

1. **Exporter** (GPU, là où sont les checkpoints et Imagenette), depuis la racine du dépôt :
   ```bash
   bash scripts/py.sh demo/export.py
   ```
   Il exporte ce qu'il trouve et saute le reste : à lancer sur la machine de LeJEPA et sur celle d'I-JEPA et du MAE.
   Pour chaque modèle, il affiche la précision de la sonde sur le test propre à côté de celle du JSON : elles doivent être proches.
   Un checkpoint qui a changé de place : `--ckpt lejepa_propre=/chemin/model.pt`.

2. **Tester en local** (facultatif) : `pip install -r demo/requirements.txt gradio`, puis `python demo/app.py`.

3. **Le Space** : [huggingface.co/spaces/Ykuzaa/ssl-robustesse-corruptions](https://huggingface.co/spaces/Ykuzaa/ssl-robustesse-corruptions) (SDK Gradio, CPU basic gratuit). Tant que `images/` et `models/` n'y sont pas, il affiche « démo en préparation ».

4. **Envoyer les fichiers** (`pip install -U huggingface_hub`, puis `hf auth login` avec un token en écriture) :
   ```bash
   SPACE=Ykuzaa/ssl-robustesse-corruptions
   hf upload $SPACE demo . --repo-type space          # app, README, images, et models/ s'il est là
   hf upload $SPACE src/ssl_kit ssl_kit --repo-type space
   ```
   Si les modèles sont sur deux machines, lancer depuis chacune `hf upload $SPACE demo/models models --repo-type space` : les fichiers déjà envoyés restent.

MAE et I-JEPA reprennent le code officiel de Meta (licence CC BY-NC 4.0), d'où la licence de la démo.
