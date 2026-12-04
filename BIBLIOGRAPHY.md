# Bibliographie

Les quatre papiers sur lesquels repose le projet : les trois méthodes comparées, et le benchmark de corruptions qui sert à les évaluer.


## Les trois méthodes

- **He et al. (2022)**. *Masked Autoencoders Are Scalable Vision Learners* — [arXiv:2111.06377](https://arxiv.org/abs/2111.06377)
  → MAE : l'encodeur voit 25 % des patches, un décodeur reconstruit les pixels des autres. La méthode qui prédit des pixels.
- **Assran et al. (2023)**. *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture* — [arXiv:2301.08243](https://arxiv.org/abs/2301.08243)
  → I-JEPA : on masque aussi des blocs de l'image, mais on prédit leurs embeddings, donnés par un encodeur cible (moyenne mobile de l'encodeur). Pas d'augmentation photométrique.
- **Balestriero & LeCun (2025)**. *LeJEPA* — [arXiv:2511.08544](https://arxiv.org/abs/2511.08544) · code : https://github.com/rbalestr-lab/lejepa
  → Plusieurs vues augmentées d'une même image, rapprochées dans l'espace latent, et SIGReg qui pousse les embeddings vers une gaussienne isotrope. Ni encodeur cible, ni stop-gradient.


## Le benchmark de corruptions

- **Hendrycks & Dietterich (2019)**. *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations* — [arXiv:1903.12261](https://arxiv.org/abs/1903.12261)
  → ImageNet-C : 15 corruptions (bruit, flou, météo, numérique) à 5 sévérités, plus 4 de validation. Définit le CE, le mCE et le Relative mCE, qu'on reprend en normalisant par notre propre modèle entraîné sur images propres plutôt que par AlexNet.
