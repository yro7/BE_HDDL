"""LightningModule I-JEPA : encodeur contexte, prédicteur, encodeur cible en EMA.

LR, weight decay et momentum changent à chaque pas, comme dans train.py officiel (schedules.py).
"""
import copy

import lightning as L
import torch

from .loss import ijepa_loss
from .models import build_encoder_predictor
from .schedules import ema_at, lr_at, wd_at


class IJEPAModule(L.LightningModule):
    def __init__(self, model: dict, mask: dict, data: dict, optim: dict):
        super().__init__()
        self.save_hyperparameters()
        self.optim_cfg = optim
        self.encoder, self.predictor = build_encoder_predictor(
            model["name"], mask["patch_size"], data["crop_size"], model["pred_depth"], model["pred_emb_dim"])
        self.target_encoder = copy.deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad = False
        self.total_steps = 0
        self.last_lr = self.last_wd = self.last_ema = float("nan")

    def configure_optimizers(self):
        def split(module):
            decay = [p for n, p in module.named_parameters() if "bias" not in n and p.ndim != 1]
            no_decay = [p for n, p in module.named_parameters() if "bias" in n or p.ndim == 1]
            return decay, no_decay

        enc_d, enc_n = split(self.encoder)
        pred_d, pred_n = split(self.predictor)
        groups = [
            {"params": enc_d}, {"params": pred_d},
            {"params": enc_n, "WD_exclude": True, "weight_decay": 0},
            {"params": pred_n, "WD_exclude": True, "weight_decay": 0},
        ]
        return torch.optim.AdamW(groups, lr=self.optim_cfg["start_lr"])

    def on_train_start(self):
        self.total_steps = self.trainer.num_training_batches * self.trainer.max_epochs

    def training_step(self, batch, batch_idx):
        (imgs, _), masks_enc, masks_pred = batch
        o = self.optim_cfg
        step = self.trainer.global_step + 1
        self.last_lr = lr_at(step, int(o["warmup"] * self.trainer.num_training_batches), self.total_steps,
                             o["start_lr"], o["lr"], o["final_lr"])
        self.last_wd = wd_at(step, self.total_steps, o["wd"], o["final_wd"])
        for g in self.optimizers().optimizer.param_groups:
            g["lr"] = self.last_lr
            if not g.get("WD_exclude", False):
                g["weight_decay"] = self.last_wd
        loss = ijepa_loss(self.encoder, self.predictor, self.target_encoder, imgs, masks_enc, masks_pred)
        self.log("train/loss", loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=len(imgs))
        return loss

    def on_train_batch_end(self, outputs, batch, batch_idx):
        o = self.optim_cfg
        self.last_ema = ema_at(self.trainer.global_step - 1, self.total_steps, o["ema"][0], o["ema"][1])
        with torch.no_grad():
            tp = list(self.target_encoder.parameters())
            torch._foreach_mul_(tp, self.last_ema)
            torch._foreach_add_(tp, [p.detach() for p in self.encoder.parameters()], alpha=1.0 - self.last_ema)
