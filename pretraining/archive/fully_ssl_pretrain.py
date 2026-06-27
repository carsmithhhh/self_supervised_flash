'''
File: fully_ssl_pretrain.py
---------------------------
Implements options to pretrain using MAE and DINO pretext tasks. Similar to 'hybrid_pretrain2.py'
except for fully SSL formulations. No weighting based on inverse class frequency, instead we weight
tokens above a certain amplitude threshold as 100x. 
'''

import math
import torch
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler
from sklearn.metrics import average_precision_score
from tqdm import tqdm
import os

######################## Settings ##################################
CURRENT_CKPT_PATH = "/sdf/home/c/carsmith/sdf_data/flash_detection_data/flash_files/2026_ssl/depths_11/"
SAVE_CKPT = True

os.makedirs(CURRENT_CKPT_PATH, exist_ok=True)

####################################################################

def ssl_pretraining(student, teacher, train_loader, val_loader, optimizer, scheduler, 
                    device, epochs=10, logger=None, use_dino=False, use_mae=True, scale_norm=5,
                    token_size=10, return_mae=False, start_epoch=0):
    
    # define dictionary to store training metrics
    logger.config.update({
        "decoder_factor": student.d_decoder_factor,
        "decoder_depth": student.decoder_depth,
        "mae_masking_ratio": student.mae_masking_ratio
    })

    results = {
        'dino_loss': [],
        'mae_loss': [],
        'total_loss': [],
        'detection_probe_acc': [],
        'mae_batch': [],
        'attn_maps': [],
        'attn_data': []
    }
    if not use_dino:
        results.pop('dino_loss')
    if not use_mae:
        results.pop('mae_loss')
    if not return_mae:
        results.pop('mae_batch')
        results.pop('attn_maps')
        results.pop('attn_data')

    # instantiate counter for step and offset
    step = start_epoch * len(train_loader)  # so EMA lambda and teacher temp resume correctly
    print("step: ", step)
    print("start_epoch: ", start_epoch)

    total_steps = len(train_loader) * epochs
    eps = 1e-8  # Use larger epsilon for numerical stability in cross-entropy

    # DINO settings
    if use_dino:
        # center = torch.zeros(student.num_prototypes).to(device)
        # 02.20 - TESTING NEW CENTER INITIALIZING WITH WARM UP
        # center = torch.zeros(student.num_prototypes).to(device)
        # center_initialized = False
        # center_warmup_batches = 10
        # center_accum = torch.zeros(student.num_prototypes).to(device)
        # center_count = 0
        
        #momentum = 0.9
        temp_student = 0.1
        
    for epoch in range(start_epoch, epochs):
        total_loss = 0.0
        dino_loss = 0.0
        mae_loss = 0.0

        student.train()
        for param in student.parameters():
            param.requires_grad = True

        ############# TESTING VAL ################
        # Instantiate val optimizer with NEW HEAD
        # head = DetectionMLP()
        # total_head_params = sum(p.numel() for p in head.parameters())
        # print(f"Total number of parameters: {total_head_params:,}")
        
        # val_optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
        # val_epochs = 1

        # val_results = validate(student, head, val_loader, val_optimizer, scale_norm, val_epochs, device, logger)
        # student.train()
        # for param in student.parameters():
        #     param.requires_grad = True
#         return
        ################################################
       
        train_progress = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}", leave=False, position=0, disable=True)

        for i, (data, _, _, _, _, _, token_weights) in enumerate(train_progress):
            student.train()
            for param in student.parameters():
                param.requires_grad = True

            optimizer.zero_grad(set_to_none=True)
            data, token_weights = data.to(device), token_weights.to(device)
            data = torch.arcsinh(data / scale_norm)

            # Dino forward pass
            ### TESTING 2.23 -> Removing symmetric loss, only student sees masked waveforms
            d_loss = torch.tensor(0.0, device=device)
            temp_teacher=0.0
            if use_dino:
                s2 = student(data, mode='dino_pretraining', masking='mask')
                
                with torch.no_grad():
                    teacher.eval()
                    for p in teacher.parameters():
                        p.requires_grad = False
                    t1 = teacher(data, mode='dino_pretraining', masking='no_mask')

                # Warming up the teacher temperature over the first 10 epochs
                # Higher temperatures prevent softmax overflow; cooler temps come later
                warmup_t_temp_steps = (total_steps // epochs) * 10
                temp_teacher = min(0.07, 0.15 + (step / warmup_t_temp_steps) * (0.07 - 0.15))
                # temp_teacher = 0.07 - (step / total_steps) * (0.07 - 0.04) 

                # 2.24 - TRY WITH SINKHORN-KNOPP
                B, L, K = t1.shape
                t1_flat = t1.reshape(B * L, K)
                teacher_targets = sinkhorn_knopp(t1_flat / temp_teacher)  # soft, uniform assignments
                teacher_targets = teacher_targets.reshape(B, L, K)
                #print("Teacher targets: ", teacher_targets)

                # Use log_softmax for numerical stability (always preferred over softmax + log)
                student_log_probs = F.log_softmax(s2 / temp_student, dim=-1)

                # For entropy computations in logging
                student_probs = F.softmax(s2 / temp_student, dim=-1)

                # Check for NaNs in intermediate computations
                if torch.isnan(t1).any() or torch.isnan(s2).any():
                    print("WARNING: NaN detected in teacher/student logits before loss computation")
                    print(f"  t1 range: {t1.min():.3f} to {t1.max():.3f}")
                    print(f"  s2 range: {s2.min():.3f} to {s2.max():.3f}")
                

                # Use log_probs (numerically stable) instead of log(probs)
                # Clamp teacher_targets to avoid log(0)
                teacher_targets_safe = torch.clamp(teacher_targets, min=eps)
                d_loss = -(teacher_targets_safe * student_log_probs).sum(dim=-1)  # [B, L]
                
                # Check for NaNs in loss before weighting
                if torch.isnan(d_loss).any():
                    print("WARNING: NaN in d_loss before weighting")
                    print(f"  teacher_targets range: {teacher_targets.min():.6e} to {teacher_targets.max():.6f}")
                    print(f"  student_log_probs range: {student_log_probs.min():.3f} to {student_log_probs.max():.3f}")
                
                # clamp prevents division by zero (denom must be at least 1)
                d_loss = (d_loss * token_weights).sum() / token_weights.sum().clamp(min=1)  # weighted mean

                # s2_probs = F.softmax(s2 / temp_student, dim=-1)
                # t1_probs = F.softmax((t1 - center) / temp_teacher, dim=-1)

                # kl_12 = (t1_probs * (s2_probs + eps).log()).sum(dim=-1)
                # d_loss = -(kl_12 * token_weights).sum() / token_weights.sum()  # weighted mean
                
                # # Update center
                # with torch.no_grad():
                #     batch_mean = t1.mean(dim=(0, 1))  # [num_prototypes]
                #     if not center_initialized:
                #         center_accum += batch_mean
                #         center_count += 1
                #         if center_count >= center_warmup_batches:
                #             center = center_accum / center_count
                #             center_initialized = True
                #     else:
                #         center = momentum * center + (1 - momentum) * batch_mean # old update without warmup that would be applied every epoch
            
            # MAE forward pass
            masked_loss = torch.tensor(0.0, device=device)
            if use_mae:
                # 4.08 - DEBUG MASKING
                # data, x_visible, visible_idx, vis_lengths = student(data, mode='masked_reco')
                # return data, x_visible, visible_idx, vis_lengths

                x_recon, target_recon, mask = student(data, mode='masked_reco') # mask: [B, L_tokens], 1=masked, 0=visible

                # Upsample token mask to waveform space
                mask_wave = mask.unsqueeze(1).repeat_interleave(token_size, dim=-1)  # [B, 1, L_waveform]
                token_weights_wave = token_weights.repeat_interleave(token_size, dim=1).unsqueeze(1)

                # Only compute loss on masked positions
                reco_error = ((x_recon - target_recon) ** 2) * mask_wave * token_weights_wave
                masked_loss = reco_error.sum() / (mask_wave * token_weights_wave).sum().clamp(min=1)

                if return_mae:
                    results["mae_batch"] = x_recon, target_recon, mask_wave, token_weights_wave

                    # Finding attention maps
                    # attn_maps = {}
                    # hooks = []
                    # for i, layer in enumerate(student.conformer.conformer_layers):
                    #     hooks.append(layer.register_forward_hook(make_hook(i, attn_maps)))

                    # with torch.no_grad():
                    #     student.eval()
                    #     _ = student(data, mode='just_embeddings')

                    # for h in hooks:
                    #     h.remove()

                    # results["attn_maps"] = attn_maps
                    # results["attn_data"] = data

                    return results

                
            loss = (d_loss + masked_loss)
            
            # Check for NaN in loss before backward
            if torch.isnan(loss):
                print(f"WARNING: Loss is NaN at iteration {i}, epoch {epoch}")
                print(f"  d_loss: {d_loss}, masked_loss: {masked_loss}")
                continue  # Skip this batch
            
            loss.backward()

            grad_norm = _compute_grad_norm(
                [p for p in list(student.parameters()) if p.requires_grad and p.grad is not None]
            )
            
            # Check for NaN/inf in gradients before clipping
            has_nan_grad = False
            has_inf_grad = False
            for p in student.parameters():
                if p.grad is not None:
                    if torch.isnan(p.grad).any():
                        has_nan_grad = True
                    if torch.isinf(p.grad).any():
                        has_inf_grad = True
            
            if has_nan_grad:
                print(f"WARNING: NaN gradients detected at iteration {i}, epoch {epoch}")
                optimizer.zero_grad(set_to_none=True)
                continue  # Skip optimizer step
            if has_inf_grad:
                print(f"WARNING: Inf gradients detected at iteration {i}, epoch {epoch}")
            
            torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=2.0)  # Slightly relaxed clipping
            optimizer.step()

            # EMA teacher update
            if use_dino:
                # Check if NaNs originate in the student network
                student_nan = any(torch.isnan(p).any() for p in student.parameters())
                #(f"Student weights NaN after optimizer step: {student_nan}")

                step += 1
                lambda_coef = 1.0 - 0.5 * (1.0 - 0.996) * (1 + math.cos(math.pi * step / total_steps))
                with torch.no_grad():
                    for t_param, s_param in zip(teacher.parameters(), student.parameters()):
                        t_param.data.mul_(lambda_coef).add_(s_param.data, alpha=1-lambda_coef)

            # Logging (scale back for actual loss values)
            total_loss += loss.item() 
            if use_dino:
                dino_loss += d_loss.item()
            if use_mae:
                mae_loss += masked_loss.item()

            train_progress.set_postfix({"train_loss": total_loss/(i+1)})

            # Periodic cache clearing
            if (i % 50) == 0:
                torch.cuda.empty_cache()

            # Log every 10 iterations

            if (i % 50) == 0 and logger is not None:
                # Computing DINO prototype usage for tuning
                if use_dino:
                    # Entropy of student and teacher distributions
                    s_entropy = -(student_probs * (student_probs + eps).log()).sum(dim=-1).mean()
                    t_entropy = -(teacher_targets * (teacher_targets + eps).log()).sum(dim=-1).mean()
                    max_entropy = math.log(student.num_prototypes)

                    # Prototype usage: how many prototypes get >1% avg probability mass
                    avg_s = student_probs.mean(dim=(0, 1))  # [num_prototypes]
                    prototypes_used = (avg_s > (1.0 / student.num_prototypes) * 0.5).sum().item()
                    logger.log({
                        "student_entropy": s_entropy.item(),
                        "teacher_entropy": t_entropy.item(),
                        "student_entropy_frac": (s_entropy / max_entropy).item(),  # 1.0 = uniform, 0.0 = collapsed
                        "teacher_entropy_frac": (t_entropy / max_entropy).item(),
                        "prototypes_used": prototypes_used,
                    })
                            
                logger.log({
                    "iter": i + epoch * len(train_loader),
                    "train_loss": total_loss / (i+1),
                    "dino_loss": dino_loss / (i+1),
                    "mae_loss": mae_loss / (i+1),
                    "lr": optimizer.param_groups[0]['lr'],
                    "grad_norm": grad_norm,
                    "temp_teacher": temp_teacher,
                })

        if use_dino:
            results['dino_loss'].append(dino_loss / len(train_loader))
            logger.log({"dino_loss": dino_loss / len(train_loader)})
        if use_mae:
            results['mae_loss'].append(mae_loss / len(train_loader))
            logger.log({"mae_loss": mae_loss / len(train_loader)})
        results['total_loss'].append(total_loss / len(train_loader))

        # Validation - Detection Probe
        if (epoch + 1) % 1 == 0:
            torch.cuda.empty_cache()  # Clear before validation
            logger.log({
                "epoch": epoch + 1
            })
            
            # Instantiate val optimizer
            head = DetectionMLP(d_model=student.d_model)
            total_head_params = sum(p.numel() for p in head.parameters())
            print(f"Total number of parameters: {total_head_params:,}")
            
            val_optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
            val_epochs = 1

            val_results = validate(student, head, val_loader, val_optimizer, scale_norm, val_epochs, device, logger)
        
        # Update learning rate
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                # ReduceLROnPlateau needs validation loss
                if epoch % val_epochs == 0:
                    scheduler.step(val_results["eval_loss"])
            else:
                scheduler.step()

        # Save periodic checkpoint
        if SAVE_CKPT and CURRENT_CKPT_PATH and (epoch + 1) % 1 == 0:
            torch.save({
                'epoch': epoch,
                'backbone_state_dict': student.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
            }, os.path.join(CURRENT_CKPT_PATH, f"checkpoint_epoch_{epoch+1}.pth"))

    return results

################################## Detection Head for Validation ##################################
# Detection Head for Validation Probe During Pretraining: MLP
class DetectionMLP(nn.Module):
    def __init__(self, d_model=256):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv1d(d_model, d_model // 2, kernel_size=1),
            nn.ReLU(),
            nn.Conv1d(d_model // 2, 1, kernel_size=1),
        )

    def forward(self, x):  # [B, L, C]
        x = x.transpose(1, 2)          # [B, C, L]
        x = F.interpolate(x, size=8000, mode="linear", align_corners=False)
        det_logits = self.proj(x)      # [B, 1, 8000]
        return det_logits

def validate(backbone, head, val_loader, optimizer, scale_norm, epochs, device, logger=None):
    backbone.eval()
    for param in backbone.parameters():
        param.requires_grad = False

    head.to(device)
    head.train()
    for param in head.parameters():
        param.requires_grad = True

    results = {
        # "train_loss": [], 
        # "train_true_acc": [], 
        "eval_loss": [], 
        "eval_true_acc": [],
        "eval_prauc": []
    }

    # 1 epoch of training the detection head
    for epoch in range(epochs):
        # epoch_loss = 0.0
        # epoch_acc = 0.0
        # running_loss = 0.0
        # running_acc = 0.0
        global_step = 0
    
        train_iter = tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} (train)", leave=False, disable=True)
        
        #data, _, _, _, _, _, token_weights
        for batch_idx, (data, target, hit_times, _, _, _, _) in enumerate(train_iter):
            data = data.to(device)
            data = torch.arcsinh(data / scale_norm)

            optimizer.zero_grad()

            # Forward pass
            embeddings = backbone(data, mode="just_embeddings")
            class_output = head(embeddings)

            # Compute loss
            loss, _, _ = mined_bce_loss(data, hit_times, class_output, device)

            # Backward pass
            loss.backward()
            # Compute gradient norm (after clipping)
            grad_norm = _compute_grad_norm(
                [p for p in list(head.parameters()) if p.requires_grad and p.grad is not None]
            )
            torch.nn.utils.clip_grad_norm_(head.parameters(), max_norm=1.0)

            optimizer.step()

            global_step += 1

    # Validate the detection head
    backbone.eval()
    head.eval()
    eval_loss = 0.0
    eval_acc = 0.0
    eval_prauc = 0.0
    eval_pos_acc = 0.0
    eval_pur = 0.0

    with torch.no_grad():
        val_iter = tqdm(val_loader, desc=f"Epoch 1 (val)", leave=False, disable=True)
        for data, _, hit_times, _, _, _, _ in val_iter:
            data = data.to(device)
            data = torch.arcsinh(data / scale_norm)
            
            embeddings = backbone(data, mode="just_embeddings")
            class_output = head(embeddings)
            
            loss, true_acc, pr_auc = mined_bce_loss(data, hit_times, class_output, device)
            
            pos_acc = overall_class_acc(hit_times, class_output, device)
            pur = overall_class_purity(hit_times, class_output, device)
                
            eval_loss += loss.item()
            eval_acc += true_acc.item()
            eval_prauc += pr_auc.item()
            eval_pos_acc += pos_acc
            eval_pur += pur

    avg_eval_loss = eval_loss / len(val_loader)
    avg_eval_acc = eval_acc / len(val_loader)
    avg_eval_prauc = eval_prauc / len(val_loader)
    avg_eval_pos_acc = eval_pos_acc / len(val_loader)
    avg_eval_pur = eval_pur / len(val_loader)
    
    if logger is not None:
        logger.log({
            "val/loss": avg_eval_loss,
            "val/acc": avg_eval_acc,
            "val/prauc": avg_eval_prauc,
            "val/pos_acc": avg_eval_pos_acc,
            "val/purity": avg_eval_pur,
            "global_step": global_step,
            "epoch": epoch
        })

    results["eval_loss"].append(avg_eval_loss)
    results["eval_true_acc"].append(avg_eval_acc)
    results["eval_prauc"].append(avg_eval_prauc)
    
    print(f"Epoch {epoch+1}: Val Loss={avg_eval_loss:.4f}, "
            f"Val Acc={avg_eval_acc:.4f}, Val PR-AUC={avg_eval_prauc:.4f}")
    
    return results

'''
02.13 - modified to calculate PR-AUC curve
'''
def mined_bce_loss(data, hit_times, class_output, device):
    data = data.squeeze(1)
    N, L = data.shape
    target = torch.zeros((N, L), dtype=torch.float32).to(device)
    wf_width = 700 # rough
    rng = np.random.default_rng()

    sampled_indices = torch.zeros((N, L), dtype=torch.bool, device=device)

    for i, times in enumerate(hit_times):
        if (
            times is None 
            or (isinstance(times, (list, np.ndarray)) and len(times) == 0)
            or (isinstance(times, (list, np.ndarray)) and np.all(np.array(times) < 0))
        ):
            continue  # no flashes

        if torch.is_tensor(times):
            times = times.detach().cpu().numpy().flatten()
        elif np.isscalar(times):
            times = [times]
        else:
            times = np.asarray(times).flatten()

        hit_indices = []
        for j, t in enumerate(times):
            if t < 0:
                pass
            else:
                t_idx = int(np.clip(t, 0, L - 1))
                target[i, t_idx] = 1.0
                sampled_indices[i, t_idx] = True
                hit_indices.append(t_idx)

        # Hard negative mining: 500 negative bins within wf_width of any hit time (but not the hit time itself)
        wf_neg_candidates = set()
        for t_idx in hit_indices:
            start = max(0, t_idx)
            end = min(L, t_idx + wf_width + 1)
            wf_neg_candidates.update(range(start, end))
            
        wf_neg_candidates.difference_update(hit_indices)
        wf_neg_candidates = list(wf_neg_candidates)
        if len(wf_neg_candidates) > 0:
            chosen_wf_neg = rng.choice(wf_neg_candidates, size=min(500, len(wf_neg_candidates)), replace=False)
            sampled_indices[i, chosen_wf_neg] = True

        # Random negative mining: 100 random bins outside wf_width of any hit and not a hit
        all_indices = set(range(L))
        forbidden = set(hit_indices).union(wf_neg_candidates)
        random_neg_candidates = list(all_indices - forbidden)
        if len(random_neg_candidates) > 0:
            chosen_rand_neg = rng.choice(random_neg_candidates, size=min(100, len(random_neg_candidates)), replace=False)
            sampled_indices[i, chosen_rand_neg] = True
            
    masked_class_output = class_output.squeeze(1)[sampled_indices]  # shape: [num_selected]
    masked_target = target[sampled_indices]
    
    # BCE Loss Calculation
    if masked_target.numel() == 0:
        class_loss = torch.tensor(0.0, device=device, requires_grad=True)
    else:
        n_pos = masked_target.sum().item()
        n_total = masked_target.numel()
        n_neg = n_total - n_pos
        pos_weight_val = n_neg / max(1, n_pos)
        
        pos_weight = torch.tensor([pos_weight_val], device=masked_target.device)
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        class_loss = criterion(masked_class_output, masked_target)

        # PR-AUC calculation (no grads)
        with torch.no_grad():
            probs = torch.sigmoid(masked_class_output).detach().cpu().numpy()
            targets_np = masked_target.detach().cpu().numpy()

            if targets_np.sum() == 0 or targets_np.sum() == len(targets_np):
                pr_auc_val = 0.0 # undefined if only one class is present
            else:
                pr_auc_val = average_precision_score(targets_np, probs)

    predictions = (torch.sigmoid(masked_class_output) > 0.5).float()
    true_accuracy = (predictions == masked_target).float().mean()
    pr_auc = torch.tensor(pr_auc_val, device=device)

    return class_loss, true_accuracy, pr_auc

# Calculates correctly identified hits / # of true hits 
def overall_class_acc(hit_times, class_output, device): # computed per batch
    '''
    Parameters:
        - hit_times: list of arrays, truth hit times for each sample
        - class_output: [B, 1, L] per-bin logits
    '''
    with torch.no_grad():
        B, _, L = class_output.shape
        class_output = class_output.squeeze(1)  # [B, L]
        mask = (torch.sigmoid(class_output) > 0.5)  # [B, L]

        batch_accs = []
        for i in range(B):
            # predicted hit indices for this sample
            pred_hits = set(torch.nonzero(mask[i], as_tuple=False).squeeze(1).tolist())

            # true hit indices for this sample
            true_hits = set(int(t) for t in hit_times[i] if t > 0)

            if len(true_hits) > 0:
                correct_hits = len(true_hits.intersection(pred_hits))
                acc = correct_hits / len(true_hits) # ACCURACY: DIVIDE BY # TRUE BINS
            else:
                acc = 0.0
            batch_accs.append(acc)

    return sum(batch_accs) / len(batch_accs)

# Calculates how many of the identified hits are actually hits
def overall_class_purity(hit_times, class_output, device): # computed per batch
    with torch.no_grad():
        B, _, L = class_output.shape
        class_output = class_output.squeeze(1)  # [B, L]
        mask = (torch.sigmoid(class_output) > 0.5)  # [B, L]

        batch_accs = []
        for i in range(B):
            # predicted hit indices for this sample
            pred_hits = set(torch.nonzero(mask[i], as_tuple=False).squeeze(1).tolist())

            # true hit indices for this sample
            true_hits = set(int(t) for t in hit_times[i] if t > 0)

            if len(pred_hits) > 0:
                correct_hits = len(true_hits.intersection(pred_hits))
                acc = correct_hits / len(pred_hits) # PURITY -> DIVIDE BY # PREDICTED BINS
            else:
                acc = 0.0
            batch_accs.append(acc)
    
    return sum(batch_accs) / len(batch_accs)

def _compute_grad_norm(parameters, norm_type: float = 2.0):
    """Compute gradient norm for given parameters (returns python float)."""
    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]
    grads = [p.grad.detach() for p in parameters if p.grad is not None]
    if len(grads) == 0:
        return 0.0
    if norm_type == float("inf"):
        total_norm = max(g.abs().max().item() for g in grads)
    else:
        total_norm = torch.norm(torch.stack([torch.norm(g, norm_type) for g in grads]), norm_type).item()
    return float(total_norm)

# Centering operation from dino v2 for teaher network logits
def sinkhorn_knopp(scores, n_iterations=3, epsilon=0.05):
    """Sinkhorn-Knopp algorithm with numerical stability.
    
    Args:
        scores: [N, K] logits
        n_iterations: Number of normalization iterations
        epsilon: Temperature for softmax
    
    Returns:
        [N, K] doubly stochastic matrix (rows and cols sum to 1)
    """
    # Subtract max for numerical stability (log-sum-exp trick)
    x = torch.exp((scores - scores.max(dim=-1, keepdim=True).values) / epsilon)
    
    eps_sinkhorn = 1e-8  # Protect against division by zero
    
    for _ in range(n_iterations):
        # normalize columns (uniform prototype usage across batch)
        col_sum = x.sum(dim=0, keepdim=True).clamp(min=eps_sinkhorn)
        x = x / col_sum
        
        # normalize rows (valid assignment distribution per token)
        row_sum = x.sum(dim=1, keepdim=True).clamp(min=eps_sinkhorn)
        x = x / row_sum
    
    return x  # [N, K], rows sum to 1


# For retrieving attn maps
def make_hook(layer_idx, attn_maps):
    def hook(module, input, output):
        x = input[0]  # [B, L, d_model] — input to the conformer layer
        with torch.no_grad():
            x_norm = module.self_attn_layer_norm(x)
            _, attn = module.self_attn(x_norm, x_norm, x_norm,
                                       need_weights=True,
                                       average_attn_weights=False)
            attn_maps[f"layer_{layer_idx}"] = attn.detach().cpu().half()  # [B, n_heads, L, L] # store as float16 to save memory
    return hook