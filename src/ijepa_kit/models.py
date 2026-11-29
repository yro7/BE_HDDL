"""Encoder et predictor I-JEPA (code officiel de Meta, vendor/) et extraction de features.

Contrat commun : `pooled_features(encoder, x) -> feat`, moyenne des tokens de patch. C'est ce qu'on évalue.
Tout ce qui respecte ce contrat passe dans l'évaluation : l'encodeur contexte, l'encodeur cible (EMA),
un réseau non entraîné (le plancher), un modèle venu d'ailleurs.
"""
import torch
import torch.nn as nn

from .vendor import vision_transformer as vit
from .vendor.tensors import trunc_normal_


def _init_weights(m: nn.Module) -> None:
    if isinstance(m, nn.Linear):
        trunc_normal_(m.weight, std=0.02)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.LayerNorm):
        nn.init.constant_(m.bias, 0)
        nn.init.constant_(m.weight, 1.0)


def build_encoder_predictor(model_name: str, patch_size: int, crop_size: int, pred_depth: int, pred_emb_dim: int):
    encoder = vit.__dict__[model_name](img_size=[crop_size], patch_size=patch_size)
    predictor = vit.vit_predictor(
        num_patches=encoder.patch_embed.num_patches, embed_dim=encoder.embed_dim,
        predictor_embed_dim=pred_emb_dim, depth=pred_depth, num_heads=encoder.num_heads)
    for module in (encoder, predictor):
        for m in module.modules():
            _init_weights(m)
    return encoder, predictor


def pooled_features(encoder: nn.Module, x: torch.Tensor) -> torch.Tensor:
    return encoder(x).mean(dim=1)
