"""Self-supervised pretraining losses.

MAE reconstruction (:func:`mae_reconstruction_loss`) is the primary objective. DINO
(:func:`dino_loss`) and temporal contrastive (:func:`temporal_contrastive_loss`) are
secondary and can be combined via the trainer's loss weights.
"""

import torch
import torch.nn.functional as F


def compute_grad_norm(parameters, norm_type=2.0):
    """Total gradient norm over ``parameters`` (for logging training stability)."""
    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]
    grads = [p.grad for p in parameters if p.grad is not None]
    if len(grads) == 0:
        return torch.tensor(0.0)
    if norm_type == float("inf"):
        return max(g.abs().max() for g in grads)
    return torch.norm(torch.stack([torch.norm(g, norm_type) for g in grads]), norm_type)


def mae_reconstruction_loss(x_recon, target, mask, token_size=10, token_weights=None):
    """Masked MSE reconstruction loss over **masked** tokens only.

    Args:
        x_recon: reconstructed waveform ``[B, 1, L]``.
        target: ground-truth waveform ``[B, 1, L]`` (same transform as the model input).
        mask: token mask ``[B, T]`` with 1 = masked (the bins the decoder must predict).
        token_size: waveform samples per token (to expand the token mask to bin space).
        token_weights: optional per-token weights ``[B, T]`` to up-weight high-signal tokens.

    Loss is averaged over masked bins (weighted if ``token_weights`` is given).
    """
    mask_wave = mask.repeat_interleave(token_size, dim=1).unsqueeze(1)  # [B, 1, L]
    weight = mask_wave
    if token_weights is not None:
        weight = weight * token_weights.unsqueeze(1).repeat_interleave(token_size, dim=2)
    reco_error = ((x_recon - target) ** 2) * weight
    return reco_error.sum() / weight.sum().clamp(min=1)


def update_center(center, teacher_logits, momentum=0.9):
    """EMA update of the DINO centering vector from teacher logits ``[B, T, K]``."""
    batch_center = teacher_logits.mean(dim=(0, 1))
    return momentum * center + (1 - momentum) * batch_center


def dino_loss(s1, s2, t1, t2, center, temp_student=0.1, temp_teacher=0.07,
              token_weights=None, eps=1e-8):
    """Symmetric DINO cross-entropy between student and (centered) teacher prototype dists.

    ``s1/s2`` are student logits for the unmasked / masked views ``[B, T, K]``; ``t1/t2``
    the teacher's. Teacher distributions are sharpened (low temp) and centered; the loss
    is the cross-view CE. Optional ``token_weights`` ``[B, T]`` up-weight key tokens.
    """
    s1p, s2p = F.softmax(s1 / temp_student, dim=-1), F.softmax(s2 / temp_student, dim=-1)
    t1p = F.softmax((t1 - center) / temp_teacher, dim=-1)
    t2p = F.softmax((t2 - center) / temp_teacher, dim=-1)

    ce_12 = t1p * (s2p + eps).log()
    ce_21 = t2p * (s1p + eps).log()
    if token_weights is not None:
        w = token_weights.unsqueeze(-1)
        ce_12, ce_21 = ce_12 * w, ce_21 * w
    return 0.5 * (ce_12.sum() + ce_21.sum()) / s1p.numel() * -1.0


def temporal_contrastive_loss(embeddings, token_labels, temperature=0.1, num_samples=512, boundary_weight=2.0):
    """Sampled InfoNCE over token embeddings, with same-class tokens as positives.

    Anchors (up to ``num_samples``) are pulled toward same-label tokens and pushed from
    different-label ones; temporally adjacent cross-class tokens (class boundaries) are
    up-weighted as hard negatives. Returns a scalar loss.
    """
    B, L, D = embeddings.shape
    emb = F.normalize(embeddings.reshape(-1, D), dim=-1)   # [N, D]
    labels = token_labels.reshape(-1)
    N = emb.size(0)

    n_anchor = min(num_samples, N)
    anchor_idx = torch.randperm(N, device=emb.device)[:n_anchor]
    anchor_emb = emb[anchor_idx]
    anchor_labels = labels[anchor_idx]

    sim = anchor_emb @ emb.T / temperature                 # [n_anchor, N]
    same_label = anchor_labels.unsqueeze(1) == labels.unsqueeze(0)

    arange = torch.arange(N, device=emb.device)
    is_self = anchor_idx.unsqueeze(1) == arange.unsqueeze(0)
    same_batch = (anchor_idx // L).unsqueeze(1) == (arange // L).unsqueeze(0)
    adjacent = ((anchor_idx % L).unsqueeze(1) - (arange % L).unsqueeze(0)).abs() <= 2
    is_boundary = same_batch & adjacent & ~same_label & ~is_self
    same_label = same_label & ~is_self

    exp_sim = torch.exp(sim)
    pos = (exp_sim * same_label.float()).sum(dim=1)
    neg_w = torch.ones_like(sim)
    neg_w[is_boundary] = boundary_weight
    neg = (exp_sim * (~same_label).float() * neg_w).sum(dim=1)

    has_pos = same_label.sum(dim=1) > 0
    if has_pos.sum() == 0:
        return torch.tensor(0.0, device=emb.device)
    loss = -torch.log(pos[has_pos] / (pos[has_pos] + neg[has_pos] + 1e-8))
    return loss.mean()
