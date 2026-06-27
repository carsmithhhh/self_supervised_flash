"""Modular self-supervised pretraining (MAE preferred; DINO + contrastive secondary)."""

from .engine import make_teacher, ssl_pretrain

__all__ = ["ssl_pretrain", "make_teacher"]
