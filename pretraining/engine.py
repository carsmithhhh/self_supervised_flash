"""Modular self-supervised pretraining loop.

:func:`ssl_pretrain` runs a single training loop that can optimize any combination of
three objectives, selected by ``losses_cfg``:

    MAE          (preferred / default) - masked waveform reconstruction.
    DINO         - prototype self-distillation with an EMA teacher.
    contrastive  - temporal InfoNCE over token embeddings.

Only the enabled losses are computed; their weighted sum is back-propagated. A DINO run
additionally needs a ``teacher`` (an EMA copy of the student). Embedding quality is
tracked every ``probe_every`` epochs via :mod:`probing`.
"""

import copy
import os

import torch
from tqdm import tqdm

from . import losses as L
from . import probing
from .schedules import cosine_ema_lambda, teacher_temp_warmup


def _save(student, optimizer, scheduler, epoch, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(
        {
            "model_state_dict": student.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "epoch": epoch,
        },
        path,
    )


def ssl_pretrain(
    student,
    train_loader,
    val_loader,
    optimizer,
    scheduler,
    device,
    epochs,
    losses_cfg,
    teacher=None,
    arcsinh_scale=5.0,
    loss_token_weighting=False,
    eval_probe="nonlinear",
    probe_every=1,
    save_every=2,
    checkpoint_dir=None,
    logger=None,
    start_epoch=0,
):
    """Pretrain ``student`` and return a dict of per-epoch metric lists.

    Args:
        losses_cfg: dict with ``use_mae/use_dino/use_contrastive`` (bool) and
            ``weights`` ``{mae, dino, contrastive}``.
        teacher: required iff ``use_dino`` — an EMA copy of the student (no grad).
        arcsinh_scale: if truthy, inputs are transformed by ``arcsinh(x/scale)`` (set the
            same value when probing/finetuning). Pass ``None``/0 to disable.
        loss_token_weighting: if True, the loader's ``token_labels`` are treated as float
            per-token loss weights (fully-SSL up-weighting of high-signal tokens) and the
            label-based probe is skipped. Off by default (then token_labels are 3-class
            labels used by the probe).
        eval_probe: ``"nonlinear"``, ``"linear"``, or ``"knn"``.
    """
    use_mae = losses_cfg.get("use_mae", True)
    use_dino = losses_cfg.get("use_dino", False)
    use_contrastive = losses_cfg.get("use_contrastive", False)
    w = {"mae": 1.0, "dino": 1.0, "contrastive": 5.0, **losses_cfg.get("weights", {})}
    if use_dino:
        assert teacher is not None, "DINO requires a teacher (EMA copy of the student)."

    transform = (lambda x: torch.arcsinh(x / arcsinh_scale)) if arcsinh_scale else None
    results = {"total_loss": [], "mae_loss": [], "dino_loss": [], "contrastive_loss": [], "probe_acc": []}

    step = start_epoch * len(train_loader)
    total_steps = epochs * len(train_loader)
    center = torch.zeros(student.num_prototypes, device=device) if use_dino else None
    temp_student = 0.1

    for epoch in range(start_epoch, epochs):
        student.train()
        for p in student.parameters():
            p.requires_grad = True
        epoch_totals = {"total": 0.0, "mae": 0.0, "dino": 0.0, "contrastive": 0.0}

        for data, _, _, _, _, _, token_labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}", leave=False):
            data, token_labels = data.to(device), token_labels.to(device)
            if transform is not None:
                data = transform(data)
            token_weights = token_labels.float() if loss_token_weighting else None

            loss = torch.zeros((), device=device)
            mae_l = dino_l = con_l = 0.0

            if use_mae:
                x_recon, target, mask = student(data, mode="masked_reco")
                mae_loss = L.mae_reconstruction_loss(x_recon, target, mask, student.token_size, token_weights)
                loss = loss + w["mae"] * mae_loss
                mae_l = mae_loss.item()

            if use_dino:
                s1 = student(data, mode="dino_pretraining", masking="no_mask")
                s2 = student(data, mode="dino_pretraining", masking="mask")
                with torch.no_grad():
                    t1 = teacher(data, mode="dino_pretraining", masking="no_mask")
                    t2 = teacher(data, mode="dino_pretraining", masking="mask")
                temp_teacher = teacher_temp_warmup(step, len(train_loader) * 3)
                dino_loss = L.dino_loss(s1, s2, t1, t2, center, temp_student, temp_teacher, token_weights)
                center = L.update_center(center, torch.cat([t1, t2], dim=0))
                loss = loss + w["dino"] * dino_loss
                dino_l = dino_loss.item()

            if use_contrastive:
                emb = student(data, mode="just_embeddings")
                con_loss = L.temporal_contrastive_loss(emb, token_labels.long())
                loss = loss + w["contrastive"] * con_loss
                con_l = con_loss.item()

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            if use_dino:  # EMA teacher update
                lam = cosine_ema_lambda(step, total_steps)
                with torch.no_grad():
                    for tp, sp in zip(teacher.parameters(), student.parameters()):
                        tp.data.mul_(lam).add_(sp.data, alpha=1 - lam)

            step += 1
            epoch_totals["total"] += loss.item()
            epoch_totals["mae"] += mae_l
            epoch_totals["dino"] += dino_l
            epoch_totals["contrastive"] += con_l

            if logger is not None and step % 50 == 0:
                logger.log({
                    "step": step,
                    "total_loss": loss.item(),
                    "mae_loss": mae_l, "dino_loss": dino_l, "contrastive_loss": con_l,
                    "grad_norm": L.compute_grad_norm(student.parameters()),
                    "lr": optimizer.param_groups[0]["lr"],
                })

        if scheduler is not None:
            scheduler.step()

        n = max(1, len(train_loader))
        results["total_loss"].append(epoch_totals["total"] / n)
        results["mae_loss"].append(epoch_totals["mae"] / n)
        results["dino_loss"].append(epoch_totals["dino"] / n)
        results["contrastive_loss"].append(epoch_totals["contrastive"] / n)

        # --- Embedding-quality probe ---
        if val_loader is not None and not loss_token_weighting and (epoch + 1) % probe_every == 0:
            if eval_probe == "knn":
                acc, class_acc = probing.run_knn_probe(student, val_loader, device, transform=transform)
            else:
                acc, class_acc = probing.run_probe(
                    student, train_loader, val_loader, device, student.d_model,
                    nonlinear=(eval_probe != "linear"), transform=transform,
                )
            results["probe_acc"].append(acc)
            if logger is not None:
                logger.log({"probe_acc": acc, **{f"probe_acc_class_{c}": a for c, a in class_acc.items()}})

        if checkpoint_dir and (epoch + 1) % save_every == 0:
            _save(student, optimizer, scheduler, epoch, os.path.join(checkpoint_dir, f"{epoch}.pth"))

    return results


def make_teacher(student):
    """Return an EMA teacher: a frozen deep copy of ``student`` (params not optimized)."""
    teacher = copy.deepcopy(student)
    for p in teacher.parameters():
        p.requires_grad = False
    return teacher
