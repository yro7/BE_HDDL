"""Suivi d'un run : temps par epoch et total, débit, kNN sur hold-out, RankMe, une ligne JSONL par epoch.

À chaque suivi (et avant l'entraînement), les features des images de requête sont gardées dans <run>/latent/ pour le GIF de l'espace latent (scripts/latent_gif.py)."""
import time

import lightning as L
import numpy as np
import torch

from .features import extract_features
from .metrics.geometry import rankme
from .metrics.probes import knn_accuracy
from .runs import append_jsonl


class RunMonitor(L.Callback):
    """kNN sur un hold-out du train (banque et requêtes tirées du train, jamais du test) pour l'encodeur contexte et l'encodeur cible."""

    def __init__(self, jsonl_path, x_train, y_train, bank_idx, query_idx, every: int = 10, k: int = 20, t: float = 0.07):
        self.path, self.every, self.k, self.t = jsonl_path, every, k, t
        self.xb, self.yb = x_train[bank_idx], torch.from_numpy(y_train[bank_idx]).long()
        self.xq, self.yq = x_train[query_idx], torch.from_numpy(y_train[query_idx]).long()
        self.t_fit = self.t_epoch = self.t_last_batch = None
        self.imgs_epoch = 0

    def on_train_start(self, trainer, pl_module):
        if trainer.current_epoch == 0:
            self._save_latent(pl_module, 0)  # encodeur non entraîné
        self.t_fit = time.perf_counter()

    def on_train_epoch_start(self, trainer, pl_module):
        torch.cuda.synchronize()
        self.t_epoch = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if batch_idx == trainer.num_training_batches - 1:
            torch.cuda.synchronize()
            self.t_last_batch = time.perf_counter()

    def _save_latent(self, pl_module, epoch):
        """Features de l'encodeur cible sur les images de requête (toujours les mêmes) : une image du GIF."""
        f = extract_features(pl_module.target_encoder, self.xq, pl_module.device)
        (self.path.parent / "latent").mkdir(exist_ok=True)
        np.save(self.path.parent / "latent" / f"ep{epoch}.npy", f.numpy().astype(np.float16))

    def _knn(self, pl_module, encoder, device):
        fb = extract_features(encoder, self.xb, device).to(device)
        fq = extract_features(encoder, self.xq, device).to(device)
        acc = knn_accuracy(fb, self.yb.to(device), fq, self.yq.to(device), k=self.k, t=self.t)
        return acc, rankme(fb), rankme(fb, centered=True)

    def on_train_epoch_end(self, trainer, pl_module):
        epoch = trainer.current_epoch + 1
        dt = self.t_last_batch - self.t_epoch
        n_imgs = trainer.num_training_batches * trainer.train_dataloader.batch_size
        row = {
            "epoch": epoch, "loss": float(trainer.callback_metrics["train/loss"]),
            "epoch_time_s": dt, "imgs_per_s": n_imgs / dt,
            "lr": pl_module.last_lr, "wd": pl_module.last_wd, "ema": pl_module.last_ema,
            "gpu_mem_gb": torch.cuda.max_memory_allocated() / 1024 ** 3,
            "elapsed_s": time.perf_counter() - self.t_fit,
        }
        if epoch == 1 or epoch % self.every == 0 or epoch == trainer.max_epochs:
            dev = pl_module.device
            t0 = time.perf_counter()
            row["knn_target"], row["rankme_target"], row["rankme_c_target"] = self._knn(pl_module, pl_module.target_encoder, dev)
            self._save_latent(pl_module, epoch)
            row["knn_context"], row["rankme_context"], row["rankme_c_context"] = self._knn(pl_module, pl_module.encoder, dev)
            row["monitor_time_s"] = time.perf_counter() - t0
        append_jsonl(self.path, row)
        print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
