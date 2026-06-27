#!/usr/bin/env python
"""Pretrain a Conformer with a self-supervised objective from a YAML config.

Usage (from the repo root):
    python pretraining/train.py --config pretraining/configs/mae.yaml

The config fully specifies the run (model, data, optimizer, losses, eval, logging,
checkpoints); see ``pretraining/configs/*.yaml``. MAE is the default/preferred objective.
"""

import argparse
import os
import random
import sys

import numpy as np
import torch
import yaml

# Make the shared top-level modules (models, data) importable when run as a script.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from data import make_dataloaders               # noqa: E402
from models import ConformerModel               # noqa: E402
from pretraining.engine import make_teacher, ssl_pretrain   # noqa: E402
from pretraining.schedules import build_optimizer, build_scheduler  # noqa: E402


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, help="Path to a YAML pretraining config.")
    p.add_argument("--epochs", type=int, help="Override train.epochs.")
    p.add_argument("--lr", type=float, help="Override optim.lr.")
    p.add_argument("--data", help="Override data.path.")
    p.add_argument("--device", help="Override train.device.")
    p.add_argument("--no-wandb", action="store_true", help="Disable wandb logging.")
    return p.parse_args()


def main():
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.lr is not None:
        cfg["optim"]["lr"] = args.lr
    if args.data is not None:
        cfg["data"]["path"] = args.data
    if args.device is not None:
        cfg["train"]["device"] = args.device
    if args.no_wandb:
        cfg.setdefault("wandb", {})["enabled"] = False

    seed = cfg.get("seed", 42)
    set_seed(seed)
    device = cfg["train"].get("device", "cuda")
    losses_cfg = cfg["losses"]
    model_cfg = cfg["model"]

    # Data
    data_cfg = cfg["data"]
    train_loader, val_loader, _ = make_dataloaders(
        data_cfg["path"],
        batch_size=data_cfg.get("batch_size", 50),
        val_ratio=data_cfg.get("val_ratio", 0.1),
        test_ratio=data_cfg.get("test_ratio", 0.0),
        seed=seed,
        normalize=data_cfg.get("normalize", False),
        token_weighting=losses_cfg.get("token_weighting", False),
        token_size=model_cfg.get("token_size", 10),
        num_workers=data_cfg.get("num_workers", 5),
    )
    print(f"train batches: {len(train_loader)}  val batches: {len(val_loader)}")

    # Model (+ EMA teacher only when DINO is enabled)
    student = ConformerModel(**model_cfg).to(device)
    n_enc = sum(p.numel() for p in student.conformer.parameters())
    print(f"conformer encoder params: {n_enc:,}  total: {sum(p.numel() for p in student.parameters()):,}")
    teacher = make_teacher(student).to(device) if losses_cfg.get("use_dino", False) else None

    optimizer = build_optimizer(student, cfg["optim"])
    scheduler = build_scheduler(optimizer, cfg["optim"], cfg["train"]["epochs"])

    logger = None
    wandb_cfg = cfg.get("wandb", {})
    if wandb_cfg.get("enabled", False):
        import wandb

        logger = wandb.init(project=wandb_cfg.get("project", "ssl_flash"), name=wandb_cfg.get("name"), config=cfg)
        wandb.watch(student, log="all", log_freq=100)

    train_cfg = cfg["train"]
    ssl_pretrain(
        student, train_loader, val_loader, optimizer, scheduler, device,
        epochs=train_cfg["epochs"],
        losses_cfg=losses_cfg,
        teacher=teacher,
        arcsinh_scale=train_cfg.get("arcsinh_scale", 5.0),
        loss_token_weighting=losses_cfg.get("token_weighting", False),
        eval_probe=train_cfg.get("eval_probe", "nonlinear"),
        probe_every=train_cfg.get("probe_every", 1),
        save_every=train_cfg.get("save_every", 2),
        checkpoint_dir=train_cfg.get("checkpoint_dir"),
        logger=logger,
    )

    final = train_cfg.get("final_checkpoint")
    if final:
        os.makedirs(os.path.dirname(os.path.abspath(final)), exist_ok=True)
        torch.save({"model_state_dict": student.state_dict()}, final)
        print(f"saved final checkpoint to {final}")

    if logger is not None:
        logger.finish()


if __name__ == "__main__":
    main()
