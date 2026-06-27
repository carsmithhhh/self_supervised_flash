"""Optimizer / LR-scheduler builders and DINO teacher schedules."""

import math

import torch
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR


def cosine_ema_lambda(step, total_steps, lambda_start=0.996, lambda_end=1.0):
    """EMA teacher momentum on a cosine schedule from ``lambda_start`` to ``lambda_end``."""
    cos_inner = math.pi * step / max(1, total_steps)
    return lambda_end - 0.5 * (lambda_end - lambda_start) * (1 + math.cos(cos_inner))


def teacher_temp_warmup(step, end_steps, t_start=0.04, t_end=0.07):
    """Linearly warm up the DINO teacher temperature over ``end_steps`` steps."""
    step = min(step, end_steps)
    return t_start + (step / max(1, end_steps)) * (t_end - t_start)


def build_optimizer(model, optim_cfg):
    """AdamW from ``{lr, weight_decay}`` (defaults 1e-4 / 0.04)."""
    return torch.optim.AdamW(
        model.parameters(),
        lr=optim_cfg.get("lr", 1e-4),
        weight_decay=optim_cfg.get("weight_decay", 0.04),
    )


def build_scheduler(optimizer, optim_cfg, epochs):
    """Linear warmup -> cosine decay (per-epoch). ``optim_cfg.warmup_epochs`` controls warmup."""
    warmup_epochs = optim_cfg.get("warmup_epochs", 5)
    warmup = LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_epochs)
    decay = CosineAnnealingLR(optimizer, T_max=max(1, epochs - warmup_epochs))
    return SequentialLR(optimizer, schedulers=[warmup, decay], milestones=[warmup_epochs])
