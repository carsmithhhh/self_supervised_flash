import os
import sys
import random
import yaml

sys.path.append("..")
sys.path.append("../..")

import numpy as np
import torch
from tqdm import tqdm

import matplotlib
matplotlib.use("Agg")  # important for cluster/headless runs
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from data_utils import make_wf_dataloaders
from model import ConformerModel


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
    seed = 42
    set_seed(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # ----------------------------
    # Paths / config
    # ----------------------------
    config = load_tsne_config("/sdf/home/c/carsmith/flash_reconstruction/self_supervised_flash/evaluate_plots/tsne_paths.yaml")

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

        model = ConformerModel(
            num_prototypes=num_prototypes,
            dino_masking_ratio=masking_ratio,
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
