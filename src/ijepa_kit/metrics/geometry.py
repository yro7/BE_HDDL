"""Structure du latent space.

- RankMe : rang effectif, pour repérer un effondrement
- invariance : cos(f(x), f(c(x))) entre une image propre et sa version corrompue
- CKA linéaire : de combien la représentation bouge quand la sévérité monte
- silhouette, dans l'espace des features et jamais dans le plan du t-SNE
"""
import torch


def rankme(feat: torch.Tensor, eps: float = 1e-7, centered: bool = False) -> float:
    """exp de l'entropie des valeurs singulières normalisées (Garrido et al. 2023). centered=True retire la moyenne des features."""
    feat = feat.float()
    s = torch.linalg.svdvals(feat - feat.mean(0, keepdim=True) if centered else feat)
    p = s / s.sum() + eps
    return torch.exp(-(p * p.log()).sum()).item()
