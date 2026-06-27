import sys
sys.path.append('..')
sys.path.append('../..')

import copy
import math
import pickle

import numpy as np
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import LambdaLR
import random
import wandb

from data_utils import WaveformDataset, RandomSpanMasking
from pretraining.utils import *
from pretraining.mae_utils import *
from pretraining.hybrid_pretrain2 import *
from pretraining.fully_ssl_pretrain import *
from model import *

# Sample before setting seed
# For MAE hyperparameter search
masking_ratio = random.choice([0.6, 0.7, 0.8])
model_dim = random.choice([120])
encoder_depth = 12 #random.choice([10, 12])
decoder_depth = 4 #random.choice([2, 4])
decoder_hidden_dim_factor = 1
num_heads = 6

seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)  # if using CUDA

g = torch.Generator()
g.manual_seed(seed)

################################## SETTINGS ##################################

RESUME_TRAINING = False

device = "cuda" if torch.cuda.is_available() else "cpu"

path = "/sdf/home/c/carsmith/sdf_data/flash_detection_data/flash_files/2026_ssl/100000_100khz_dr.npy"
ckpt_path = "/sdf/home/c/carsmith/sdf_data/flash_detection_data/flash_files/2026_ssl/debug_13/checkpoint_epoch_7.pth"

############################## Updated Utils ##################################

'''
Makes waveform dataloaders and precomputes token weights based on linear fits
'''
def make_wf_dataloaders(path, batch_size=25, val_ratio=0.1, test_ratio=0.0, generator=None, norm=True, token_size=10):
    
    load_wfs = np.load(path, allow_pickle=True)
    full_data = load_wfs

    dataset = WaveformDataset(full_data)
    
    ############## Precompute token weights (vectorized) ############
    waveforms = dataset.waveforms.cpu().numpy()   # (N, L)
    N, L = waveforms.shape
    num_tokens = L // token_size

    # Reshape to (N, num_tokens, token_size) — no copy, just a view
    tokens = waveforms[:, :num_tokens * token_size].reshape(N, num_tokens, token_size)

    # Vectorized slope computation over all N and num_tokens simultaneously
    x = np.arange(token_size, dtype=np.float32)
    x_mean = x.mean()
    x_centered = x - x_mean                                  # (token_size,)
    x_denom = np.sum(x_centered ** 2)

    y_mean = tokens.mean(axis=-1, keepdims=True)              # (N, num_tokens, 1)
    y_centered = tokens - y_mean                              # (N, num_tokens, token_size)
    all_slopes = (y_centered * x_centered).sum(axis=-1) / x_denom  # (N, num_tokens)

    # Global robust stats
    flat_slopes = all_slopes.ravel()
    med = np.median(flat_slopes)
    mad = np.median(np.abs(flat_slopes - med)) + 1e-6

    # Vectorized weights
    z = (all_slopes - med) / mad                              # (N, num_tokens)
    token_weights = slope_weights(z).astype(np.float32)       # (N, num_tokens)

    dataset.token_labels = torch.from_numpy(token_weights).float()
    ##########################################################
    # ############## NEW: Precomptue token weights ############
    # waveforms = dataset.waveforms.cpu().numpy()   # (N, L)
    # N, L = waveforms.shape
    # num_tokens = L // token_size

    # token_weights = np.zeros((N, num_tokens), dtype=np.float32)

    # x = np.arange(token_size)
    # x_mean = x.mean()
    # x_denom = np.sum((x - x_mean)**2)

    # # Compute all slopes
    # all_slopes = []
    # for i in range(N):
    #     for t in range(num_tokens):
    #         y = waveforms[i, t*token_size:(t+1)*token_size]
    #         all_slopes.append(token_slope(y))

    # all_slopes = np.array(all_slopes)

    # # Global robust stats
    # med = np.median(all_slopes)
    # mad = np.median(np.abs(all_slopes - med)) + 1e-6   

    # # Compute weights per waveform
    # for i in range(N):
    #     slopes = all_slopes[i * num_tokens : (i+1) * num_tokens]
    #     z = (slopes - med) / mad
    #     token_weights[i] = slope_weights(z)  
    
    # dataset.token_labels = torch.from_numpy(token_weights).float()
    ##########################################################

    collate_func = labelled_collate_fn(norm)

    g = generator

    total_size = len(dataset)
    val_size = int(total_size * val_ratio)
    test_size = int(total_size * test_ratio)
    train_size = total_size - val_size - test_size
    train_dataset, val_dataset, test_dataset = random_split(dataset, [train_size, val_size, test_size], generator=g)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=g,
        collate_fn=collate_func,
        num_workers=5,
        pin_memory=True,
        drop_last=False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_func,
        num_workers=5,
        pin_memory=False,
        drop_last=False
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_func,
        num_workers=5,
        pin_memory=False,
        drop_last=False
    )

    return train_loader, val_loader, test_loader

def token_slope(y):
    x = np.arange(len(y))
    x_mean = x.mean()
    y_mean = y.mean()
    return np.sum((x - x_mean) * (y - y_mean)) / np.sum((x - x_mean)**2)

def robust_z(scores, eps=1e-6):
    med = np.median(scores)
    mad = np.median(np.abs(scores - med))
    return (scores - med) / (mad + eps)

def slope_weights(z, z0=-3.0, alpha=50, beta=2.0):
    return 1.0 + alpha / (1.0 + np.exp(beta * (z - z0)))
#####################################################################################

def main():
    train_loader, val_loader, test_loader = make_wf_dataloaders(path, batch_size=50, val_ratio=0.1, test_ratio=0, generator=g, norm=False)

    ############## Instantiating Models ##############
    student = ConformerModel(mae_masking_ratio=masking_ratio, decoder_depth=decoder_depth, d_decoder_factor=decoder_hidden_dim_factor, d_model=model_dim, num_heads=6, num_layers=encoder_depth)
    if RESUME_TRAINING:
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
        student.load_state_dict(checkpoint["backbone_state_dict"])
    teacher = copy.deepcopy(student) # identical starting weights (will mirror a checkpoint)

    student, teacher = student.to(device), teacher.to(device)
    total_params = sum(p.numel() for p in student.conformer.parameters())
    decoder_params = sum(p.numel() for p in student.decoder.parameters())
    print(f"Total number of parameters in conformer encoder: {total_params:,}")
    print(f"Total number of parameters in decoder: {decoder_params:,}")

    epochs = 100

    ############## DINO learning hyperparameters ##############
    total_steps = len(train_loader) * epochs
    batch_size = train_loader.batch_size
    lr_base_rate = 1e-4

    ############## Defining Optimizer and Scheduler ##############
    optimizer = torch.optim.AdamW(student.parameters(), lr=lr_base_rate, weight_decay=0.04)
    warmup_epochs_dino = 5
    warmup = LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_epochs_dino)
    decay = CosineAnnealingLR(optimizer, T_max=epochs - warmup_epochs_dino)
    scheduler = SequentialLR(optimizer, schedulers=[warmup, decay], milestones=[warmup_epochs_dino])

    start_epoch = 0
    if RESUME_TRAINING:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if checkpoint["scheduler_state_dict"] and scheduler is not None:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = checkpoint["epoch"] + 1  # resume from next epoch
        print(f"Resuming from epoch {start_epoch}")

    # MAE learning hyperparameters
    # min_lr = 1e-4
    # optimizer = torch.optim.AdamW(student.parameters(), lr=lr_base_rate, betas=(0.9, 0.999), eps=1e-8)
    # scheduler = CosineAnnealingLR(optimizer, T_max=epochs * len(train_loader)) # simple cosine decay w/ out warmup

    ###### Version that doesn't have lr=0 for epoch 0
    def lr_lmbda(epoch):
        base_lr = optimizer.defaults["lr"]
        final_scale = min_lr / base_lr

        if epoch < warmup_epochs_dino:
            warmup_factor = epoch / warmup_epochs_dino
            return final_scale + warmup_factor * (1 - final_scale)

        progress = (epoch - warmup_epochs_dino) / max(1, epochs - warmup_epochs_dino)
        cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
        return cosine_decay * (1 - final_scale) + final_scale

    # scheduler = LambdaLR(optimizer, lr_lambda=lr_lmbda)

    logger = wandb.init(
        project="MAE_tune",
        name="depths_11",
        #id="vtejhsys",
        #resume="must",
        config={
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr_base_rate,
        }
    )
    wandb.watch(student, log="all", log_freq=100)

    #def ssl_pretraining(student, teacher, train_loader, val_loader, optimizer, scheduler, 
                        # device, epochs=10, logger=None, use_dino=True, use_mae=True, scale_norm=5,
                        # token_size=10):
    results = ssl_pretraining(student, teacher, train_loader, val_loader, optimizer, scheduler, device, epochs, logger=logger, use_dino=False, use_mae=True, start_epoch=start_epoch)
    wandb.finish()

if __name__ == "__main__":
    main()