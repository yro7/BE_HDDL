"""Vérifie, morceau par morceau, que notre code (src/) fait la même chose que l'exemple minimal officiel.

1. SIGReg : même entrée, même graine -> même valeur ?
2. Encodeur : les poids officiels chargés dans notre Encoder donnent-ils les mêmes sorties ?
3. Augmentations : statistiques des vues produites par torchvision (officiel, CPU) et par GPUAugment (nous),
   sur les mêmes images. On ne peut pas comparer vue par vue (tirages différents), seulement les distributions.

Sorties : results/exp_0_pilote/officiel_check.json, results/exp_0_pilote/officiel_augmentations.png
"""

import json
import os
import sys

import matplotlib
import numpy as np
import torch
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)
import minimal as off  # noqa: E402
from augment import MEAN, STD, GPUAugment  # noqa: E402
from lejepa import SIGReg, lejepa_loss  # noqa: E402
from models import Encoder, count_params  # noqa: E402

out = {}

# 1. SIGReg et loss
proj = torch.randn(4, 256, 16, device="cuda") * 1.3 + 0.2
vals = {}
for nom, sig in (("officiel", off.SIGReg().cuda()), ("nous", SIGReg().cuda())):
    torch.manual_seed(7)
    vals[nom] = sig(proj).item()
torch.manual_seed(7)
inv_off = (proj.mean(0) - proj).square().mean()
loss_off = off.SIGReg().cuda()(proj) * 0.02 + inv_off * 0.98
torch.manual_seed(7)
loss_nous, _, _ = lejepa_loss(proj, SIGReg().cuda(), 0.02)
out["sigreg"] = vals | {"ecart_relatif": abs(vals["officiel"] - vals["nous"]) / abs(vals["officiel"]),
                        "loss_officiel": loss_off.item(), "loss_nous": loss_nous.item()}

# 2. Encodeur (ViT-S/8, 128 px)
torch.manual_seed(0)
eo = off.ViTEncoder(proj_dim=16, patch=8).cuda().eval()
en = Encoder("vit_small", 128, 8, proj_dim=16).cuda().eval()
sd = {("head." + k[len("backbone.head."):] if k.startswith("backbone.head.") else k): v
      for k, v in eo.state_dict().items()}
missing = en.load_state_dict(sd, strict=True)
x = torch.randn(3, 2, 3, 128, 128, device="cuda")
with torch.no_grad():
    emb_o, proj_o = eo(x)
    _, emb_n, proj_n = en(x)
en2 = Encoder("vit_small", 128, 8, proj_dim=16)
out["encodeur"] = {
    "params_officiel": count_params(eo), "params_nous": count_params(en),
    "chargement_strict": str(missing),
    "ecart_max_emb": (emb_o - emb_n).abs().max().item(), "ecart_max_proj": (proj_o - proj_n).abs().max().item(),
    "drop_path_officiel": eo.backbone.blocks[-1].drop_path1.drop_prob,
    "drop_path_nous": en.backbone.blocks[-1].drop_path1.drop_prob,
    # seule différence attendue : l'init de la couche 384 -> 512 (timm vs nn.Linear par défaut)
    "std_init_tete_officiel": eo.backbone.head.weight.std().item(), "std_init_tete_nous": en2.head.weight.std().item(),
}

# 3. Augmentations : 512 images x 4 vues, mêmes images des deux côtés
xs = np.load(os.path.join(off.DATA, "train_x.npy"), mmap_mode="r")
idx = np.random.default_rng(0).choice(len(xs), 512, replace=False)
imgs = np.stack([xs[i] for i in idx])
torch.manual_seed(0)
v_off = torch.stack([off.AUG(Image.fromarray(im)) for im in imgs for _ in range(4)])
v_nous = GPUAugment(128).views(torch.from_numpy(imgs).cuda().permute(0, 3, 1, 2).contiguous(), 4).flatten(0, 1).cpu()


def stats(v):
    x = (v * STD + MEAN).clamp(0, 1)  # retour en [0, 1]
    gris = (x.std(1).mean((1, 2)) < 1e-3).float().mean()  # vues en niveaux de gris
    lap = (4 * x[:, :, 1:-1, 1:-1] - x[:, :, :-2, 1:-1] - x[:, :, 2:, 1:-1] - x[:, :, 1:-1, :-2] - x[:, :, 1:-1, 2:])
    return {"moyenne_rgb": [round(c, 4) for c in x.mean((0, 2, 3)).tolist()],
            "ecart_type_rgb": [round(c, 4) for c in x.std((0, 2, 3)).tolist()],
            "contraste_moyen": round(x.std((1, 2, 3)).mean().item(), 4),
            "saturation_moyenne": round(x.std(1).mean().item(), 4),
            "frac_gris": round(gris.item(), 4),
            "hautes_freq": round(lap.abs().mean().item(), 4)}


out["augmentations"] = {"officiel": stats(v_off), "nous": stats(v_nous)}
print(json.dumps(out, indent=1))
with open(os.path.join(ROOT, "results", "exp_0_pilote", "officiel_check.json"), "w") as fh:
    json.dump(out, fh, indent=1)

fig, axes = plt.subplots(2, 10, figsize=(13, 3))
for r, (nom, v) in enumerate((("officiel (torchvision)", v_off), ("nous (GPUAugment)", v_nous))):
    for c in range(10):
        axes[r, c].imshow((v[4 * c] * STD[0] + MEAN[0]).clamp(0, 1).permute(1, 2, 0).numpy())
        axes[r, c].axis("off")
    axes[r, 0].set_title(nom, fontsize=8, loc="left")
fig.tight_layout()
fig.savefig(os.path.join(ROOT, "results", "exp_0_pilote", "officiel_augmentations.png"), dpi=110)
