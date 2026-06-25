import os
import sys
import random

sys.path.extend(['..', '../..'])

import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import re
import yaml

from model import ConformerModel
from pretraining.fully_ssl_run import make_wf_dataloaders, mined_bce_loss, overall_class_acc, overall_class_purity

######################## Settings ##################################
CKPT_CONFIG = './evaluate/validate/ckpts.yaml'
DATA_PATH = '/sdf/home/c/carsmith/sdf_data/flash_detection_data/flash_files/2026_ssl/10000_100khz_dr.npy'

WRITE_FILE = True
OUT_FILE_PATH = './evaluate/validate/validation_results.pt'

######################## Infra ########################

# Detection MLP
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
    
# Validation Methods
def validate_detection(model, output, train_loader, val_loader, epochs, scale_norm=5, device='cuda'):
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    
    head = DetectionMLP(d_model = model.d_model)
    total_head_params = sum(p.numel() for p in head.parameters())

    head.to(device)
    head.train()
    for param in head.parameters():
        param.requires_grad = True
    val_optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)

    # Training probe
    for epoch in range(epochs):
        train_iter = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} (train)", leave=False, disable=True)

        for batch_idx, (data, target, hit_times, _, _, _, _) in enumerate(train_iter):
            data = data.to(device)
            data = torch.arcsinh(data / scale_norm)

            val_optimizer.zero_grad()

            embeddings = model(data, mode="just_embeddings")
            class_output = head(embeddings)

            loss, _, _ = mined_bce_loss(data, hit_times, class_output, device)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(head.parameters(), max_norm=2.0)
            val_optimizer.step()

    # Evaluating probe
    head.eval()
    eval_loss = 0.0
    eval_weighted_acc = 0.0
    eval_prauc = 0.0
    eval_pos_acc = 0.0
    eval_pur = 0.0

    for param in head.parameters():
        param.requires_grad = False

    with torch.no_grad():
        val_iter = tqdm(val_loader, desc=f"Epoch 1 (val)", leave=False, disable=True)

        for data, _, hit_times, _, _, _, _ in val_iter:
            data = data.to(device)
            data = torch.arcsinh(data / scale_norm)

            embeddings = model(data, mode="just_embeddings")
            class_output = head(embeddings)

            loss, weighted_acc, pr_auc = mined_bce_loss(data, hit_times, class_output, device)
            pos_acc = overall_class_acc(hit_times, class_output, device)
            pur = overall_class_purity(hit_times, class_output, device)

            eval_loss += loss.item()
            eval_prauc += pr_auc.item()
            eval_pos_acc += pos_acc
            eval_weighted_acc += weighted_acc
            eval_pur += pur

    avg_eval_loss = eval_loss / len(val_loader)
    avg_eval_wacc = eval_weighted_acc / len(val_loader)
    avg_eval_prauc = eval_prauc / len(val_loader)
    avg_eval_pos_acc = eval_pos_acc / len(val_loader)
    avg_eval_pur = eval_pur / len(val_loader)
    print(f"  [Detection] val_loss={avg_eval_loss:.4f} | prauc={avg_eval_prauc:.4f} | pos_acc={avg_eval_pos_acc:.4f} | purity={avg_eval_pur:.4f}")
    
    output["val_loss"] = avg_eval_loss
    output["val_weighted_acc"] = avg_eval_wacc
    output["val_pos_acc"] = avg_eval_pos_acc
    output["val_purity"] = avg_eval_pur
    output["val_prauc"] = avg_eval_prauc
    output["det_head_params"] = total_head_params

    return

# Validate Masked-Based Reconstruction
def validate_masked_reco(model, output, loader, scale_norm=5, device="cuda"):
    model.eval()
    for param in model.parameters():
        param.requires_grad = False

    with torch.no_grad():
        val_iter = tqdm(loader, desc=f"Epoch 1 (val)", leave=False, disable=True)
        eval_mae_loss = 0.0

        for data, _, _, _, _, _, token_weights in val_iter:
            data, token_weights = data.to(device), token_weights.to(device)
            data = torch.arcsinh(data / scale_norm) 

            with torch.autocast(device_type='cuda'):
                x_recon, target_recon, mask = model(data, mode='masked_reco') # mask: [B, L_tokens], 1=masked, 0=visible

                # Upsample token mask to waveform space
                mask_wave = mask.unsqueeze(1).repeat_interleave(model.token_size, dim=-1)  # [B, 1, L_waveform]
                token_weights_wave = token_weights.repeat_interleave(model.token_size, dim=1).unsqueeze(1)

                # Only compute loss on masked positions
                weight = mask_wave * token_weights_wave
                reco_error = ((x_recon - target_recon) ** 2) * weight
                masked_loss = (reco_error.sum() / (weight).sum().clamp(min=1)).item()
                eval_mae_loss += masked_loss
    
    avg_eval_mae_loss = eval_mae_loss / len(loader)
    print(f"  [MAE Reco]  val_mae_loss={avg_eval_mae_loss:.6f}")

    output["val_mae_loss"] = avg_eval_mae_loss

    return
    
def load_config(path):
    with open(path, "r") as f:
        config = yaml.safe_load(f)
    return config

def extract_epoch(filename):
    match = re.search(r"checkpoint_epoch_(\d+)\.pth", filename)
    return int(match.group(1)) if match else -1

######################## Running Things ########################
def main():
    # Random seeds
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    g = torch.Generator()
    g.manual_seed(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Setup so that we keep writing to same file 
    if os.path.exists(OUT_FILE_PATH):
        results = torch.load(OUT_FILE_PATH)
    else:
        results = {}

    # Data Loader
    train_loader, val_loader, _ = make_wf_dataloaders(DATA_PATH, batch_size=50, val_ratio=0.2, test_ratio=0, generator=g, norm=False)
    print("Dataloaders done.")

    # Load config info
    config = load_config(CKPT_CONFIG)
    checkpoints = config["checkpoints"]

    # Actual validation loop over ckpts
    for run_info in checkpoints:
        run_name = run_info["name"]
        run_dir_path = run_info["dir_path"]

        if run_name not in results:
            if run_name not in results:
                results[run_name] = {}
        
        model_config = run_info["model"]
        mae_masking_ratio = model_config["mae_masking_ratio"]
        num_layers = model_config["num_layers"]
        d_model = model_config["d_model"]
        num_heads = model_config["num_heads"]
        decoder_depth = model_config["decoder_depth"]
        d_decoder_factor = model_config["d_decoder_factor"]
        n_decoder_heads = model_config["n_decoder_heads"]

        model = ConformerModel(mae_masking_ratio=mae_masking_ratio, 
                               num_layers=num_layers,
                               d_model=d_model,
                               num_heads=num_heads,
                               decoder_depth=decoder_depth,
                               d_decoder_factor=d_decoder_factor,
                               n_decoder_heads=n_decoder_heads
                               ).to(device)

        # Loop over entries in the directory specified by run_dir_path
        ckpts = [
            f for f in os.listdir(run_dir_path)
            if f.startswith("checkpoint_epoch_") and f.endswith(".pth")
        ]

        ckpts = sorted(ckpts, key=extract_epoch)
        print(f"Found {len(ckpts)} checkpoints in {run_dir_path}: epochs {[extract_epoch(c) for c in ckpts]}")

        for i, ckpt_path in enumerate(ckpts):
            epoch = extract_epoch(ckpt_path)

            # Don't double-validate any checkpoints
            if epoch in results[run_name]:
                print(f"Skipping {run_name}, Epoch {epoch} (already evaluated)")
                continue

            results[run_name][epoch] = {
                "val_mae_loss": None,
                "val_loss": None,
                "val_weighted_acc": None,
                "val_pos_acc": None,
                "val_purity": None,
                "val_prauc": None,
                "det_head_params": 0.0
            }        
            checkpoint = torch.load(os.path.join(run_dir_path, ckpt_path), map_location=device, weights_only=True)
            model.load_state_dict(checkpoint["backbone_state_dict"])

            print(f"  Evaluating {run_name} | epoch {epoch} ({i+1}/{len(ckpts)})")
            validate_detection(model, results[run_name][epoch], train_loader, val_loader, epochs=10)
            validate_masked_reco(model, results[run_name][epoch], train_loader)
    
            torch.save(results, OUT_FILE_PATH)
            print(f"  Saved results to {OUT_FILE_PATH} ({len(results)} runs, {len(results[run_name])} epochs evaluated for {run_name})")
        
if __name__ == "__main__":
    main()