"""Loss I-JEPA : smooth L1 entre la prédiction des blocs masqués et la sortie normalisée de l'encodeur cible (EMA)."""
import torch
import torch.nn.functional as F

from .vendor.tensors import apply_masks, repeat_interleave_batch


def ijepa_loss(encoder, predictor, target_encoder, imgs, masks_enc, masks_pred) -> torch.Tensor:
    with torch.no_grad():
        h = target_encoder(imgs)
        h = F.layer_norm(h, (h.size(-1),))
        batch = len(h)
        h = apply_masks(h, masks_pred)
        h = repeat_interleave_batch(h, batch, repeat=len(masks_enc))
    z = encoder(imgs, masks_enc)
    z = predictor(z, masks_enc, masks_pred)
    return F.smooth_l1_loss(z, h)
