---
title: Une image abîmée, six modèles
emoji: 🖼️
colorFrom: blue
colorTo: green
sdk: static
app_file: index.html
pinned: false
license: cc-by-nc-4.0
short_description: MAE, I-JEPA et LeJEPA face à des images corrompues
---

Démo du projet IMG1 « What makes a neural network robust to corrupted images? » : [github.com/yro7/BE_HDDL](https://github.com/yro7/BE_HDDL).

On choisit une image du test d'Imagenette, une des 19 corruptions de Hendrycks & Dietterich et une sévérité, et on voit ce que reconnaissent 6 modèles : MAE, I-JEPA et LeJEPA, entraînés sur images propres ou sur bruit gaussien.
Les réponses ont été calculées à l'avance par les vrais modèles (backbone gelé, sonde linéaire entraînée sur le train propre), sur les images exactes du test corrompu du projet.
