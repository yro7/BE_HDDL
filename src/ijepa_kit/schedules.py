"""Schedules d'I-JEPA (LR, weight decay, momentum EMA), identiques au code officiel (vendor/schedulers.py, train.py).

`step` compte les pas d'optimisation à partir de 1 pour le LR et le WD (le scheduler officiel s'incrémente avant d'être lu),
et à partir de 0 pour le momentum.
"""
import math


def lr_at(step: int, warmup_steps: int, total_steps: int, start_lr: float, ref_lr: float, final_lr: float) -> float:
    t_max = total_steps - warmup_steps
    if step < warmup_steps:
        return start_lr + (step / max(1, warmup_steps)) * (ref_lr - start_lr)
    progress = (step - warmup_steps) / max(1, t_max)
    return max(final_lr, final_lr + (ref_lr - final_lr) * 0.5 * (1.0 + math.cos(math.pi * progress)))


def wd_at(step: int, total_steps: int, ref_wd: float, final_wd: float) -> float:
    progress = step / total_steps
    wd = final_wd + (ref_wd - final_wd) * 0.5 * (1.0 + math.cos(math.pi * progress))
    return max(final_wd, wd) if final_wd <= ref_wd else min(final_wd, wd)


def ema_at(step: int, total_steps: int, ema0: float, ema1: float) -> float:
    return ema0 + step * (ema1 - ema0) / total_steps
