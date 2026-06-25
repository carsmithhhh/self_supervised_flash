import os
import sys
import random
import yaml

sys.path.append("..")
sys.path.append("../..")

import numpy as np
import torch
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

import matplotlib
matplotlib.use("Agg")  # important for cluster/headless runs
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from model import ConformerModel
from data_utils import WaveformDataset, labelled_collate_fn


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
        num_workers=0,
        pin_memory=False,
        drop_last=False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_func,
        num_workers=0,
        pin_memory=False,
        drop_last=False
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_func,
        num_workers=0,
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

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
def load_tsne_config(path):
    with open(path, "r") as f:
        config = yaml.safe_load(f)
    return config


def main():
    print("=============== TSNE Main Running ===============")
    seed = 42
    set_seed(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # ----------------------------
    # Paths / config
    # ----------------------------
    config = load_tsne_config("/sdf/home/c/carsmith/flash_reconstruction/self_supervised_flash/evaluate/tsne_paths.yaml")

    data_path = config["data_path"]
    checkpoints = config["checkpoints"]

    out_dir = "./figures"
    os.makedirs(out_dir, exist_ok=True)

    batch_size = 50

    # ----------------------------
    # Data
    # ----------------------------
    g = torch.Generator().manual_seed(seed)
    train_loader, val_loader, test_loader = make_wf_dataloaders(
        data_path,
        batch_size=batch_size,
        val_ratio=0.1,
        test_ratio=0.7,
        generator=g,
        norm=False,
    )
    print("Dataloaders done.")

    for ckpt_info in checkpoints:

        # ----------------------------
        # Load model
        # ----------------------------
        ckpt_name = ckpt_info["name"]
        ckpt_path = ckpt_info["path"]

        print(f"\nProcessing checkpoint: {ckpt_name}")
        print(f"Path: {ckpt_path}")

        model_config = ckpt_info["model"]
        num_prototypes = model_config["num_prototypes"]
        masking_ratio = model_config["masking_ratio"]
        decoder_depth = model_config["decoder_depth"]
        decoder_factor = model_config["decoder_factor"]

        model = ConformerModel(
            num_prototypes=num_prototypes,
            dino_masking_ratio=masking_ratio,
            decoder_depth=decoder_depth,
            d_decoder_factor=decoder_factor
        ).to(device)

        checkpoint = torch.load(
            ckpt_path,
            map_location=device,
            weights_only=True
        )

        model.load_state_dict(checkpoint["backbone_state_dict"])
        model.eval()

        # ----------------------------
        # Extract embeddings on val set
        # ----------------------------
        all_val_embeddings = []
        all_token_labels = []

        val_progress = tqdm(val_loader, desc="Extracting embeddings", disable=True)

        with torch.no_grad():
            for batch in val_progress:
                # Your dataloader returns:
                # data, target, hit_times, photon_target, photon_list, _, token_labels
                data, target, hit_times, photon_target, photon_list, _, token_labels = batch

                data = data.to(device, non_blocking=True)
                embeddings = model(data, mode="just_embeddings")  # [B, T, D]

                all_val_embeddings.append(embeddings.cpu())
                all_token_labels.append(token_labels.cpu())

        all_val_embeddings = torch.cat(all_val_embeddings, dim=0)  # [B, T, D]
        all_token_labels = torch.cat(all_token_labels, dim=0)      # [B, T]

        print("Embeddings:", all_val_embeddings.shape)
        print("Token labels:", all_token_labels.shape)

        B, T, D = all_val_embeddings.shape
        X = all_val_embeddings.reshape(B * T, D)
        Y = all_token_labels.reshape(B * T)

        # ----------------------------
        # Downsample for t-SNE
        # ----------------------------
        n_total = B * T
        n_sample = min(100000, n_total)

        idx = torch.randperm(n_total)[:n_sample]
        X_subset = X[idx]
        Y_subset = Y[idx]

        # Convert to numpy
        X_subset = X_subset.numpy()
        Y_subset = Y_subset.numpy()

        # ----------------------------
        # Normalize + PCA
        # ----------------------------
        X_subset = StandardScaler().fit_transform(X_subset).astype(np.float32)
        X_pca = PCA(n_components=30, random_state=seed).fit_transform(X_subset)

        # ----------------------------
        # t-SNE
        # ----------------------------
        tsne = TSNE(
            n_components=2,
            perplexity=5,
            learning_rate=200,
            max_iter=1000,
            random_state=seed,
            verbose=1,
            init="pca",
        )
        embedding = tsne.fit_transform(X_pca)

        # ----------------------------
        # Plot + save
        # ----------------------------
        plt.figure(figsize=(8, 6))

        label_order = [2, 0, 1]  # background, tail, rising edge
        label_names = {0: "background", 1: "rising edge", 2: "tail"}

        for label in label_order:
            mask = (Y_subset == label)
            plt.scatter(
                embedding[mask, 0],
                embedding[mask, 1],
                label=label_names.get(label, str(label)),
                s=5,
                alpha=0.3,
            )

        plt.legend()
        plt.title(f"t-SNE: {ckpt_name}")
        plt.tight_layout()

        fig_path = os.path.join(
            out_dir,
            f"tsne_{ckpt_name}.png"
        )

        plt.savefig(fig_path, dpi=300)
        plt.close()

        print(f"Saved: {fig_path}")

if __name__ == "__main__":
    main()
