import os
import yaml
import torch
import torch.nn.functional as F
import numpy as np
from model import ConformerModel
from pretraining.fully_ssl_run import make_wf_dataloaders
from pretraining.fully_ssl_pretrain import DetectionMLP, mined_bce_loss
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

######################## Settings ##################################
CKPT_CONFIG = './evaluate/validate/ckpts.yaml'
DATA_PATH = '/sdf/home/c/carsmith/sdf_data/flash_detection_data/flash_files/2026_ssl/10000_100khz_dr.npy'
SCALE_NORM = 5
WAVEFORM_BATCH_ID = 0  # which waveform in the batch to plot
DETECTION_THRESHOLD = 0.5  # logit threshold for peak detection

def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def extract_epoch(filename):
    import re
    match = re.search(r"checkpoint_epoch_(\d+)\.pth", filename)
    return int(match.group(1)) if match else -1

def get_pred_hits(logits, threshold=0.5):
    """
    Given detection logits [1, 8000], return list of (score, position) tuples
    above threshold, as expected by plot_one (t[1] is the position).
    """
    probs = torch.sigmoid(logits.squeeze(0).squeeze(0))  # [8000]
    above = (probs > threshold).nonzero(as_tuple=False).squeeze(-1)

    if len(above) == 0:
        return []

    # Cluster adjacent detections, take peak of each cluster
    hits = []
    cluster_start = above[0].item()
    cluster_indices = [above[0].item()]

    for i in range(1, len(above)):
        pos = above[i].item()
        if pos == cluster_indices[-1] + 1:
            cluster_indices.append(pos)
        else:
            # Emit peak of completed cluster
            peak = cluster_indices[torch.argmax(probs[cluster_indices]).item()]
            hits.append((probs[peak].item(), torch.tensor(peak)))
            cluster_indices = [pos]

    # Emit last cluster
    peak_idx = max(cluster_indices, key=lambda p: probs[p].item())
    hits.append((probs[peak_idx].item(), torch.tensor(peak_idx)))

    return hits

def plot_residuals_all_models(wf, ticks, hit_times, waveform_batch_id, pred_hits_dict, save_path=None):
    n_models = len(pred_hits_dict)
    n_cols = 2
    n_rows = int(np.ceil(n_models / n_cols))
    fig = plt.figure(figsize=(14, 4 * n_rows))
    gs = gridspec.GridSpec(
        2 * n_rows, n_cols,
        width_ratios=[1] * n_cols,
        height_ratios=[5, 2] * n_rows,
        hspace=0.04, wspace=0.3
    )

    # Helper plotting function
    def plot_one(ax_top, ax_bottom, pred_hits, title):
        ax_top.set_title(title, fontsize=14)
        ax_top.plot(ticks, wf.squeeze(0).squeeze(0).cpu(), alpha=1, label='Waveform')

        # True hits
        true_ints = [int(t) for t in hit_times[waveform_batch_id]]
        for j, t in enumerate(true_ints):
            if t >= 0:
                ax_top.axvline(
                    x=t, color='r', linestyle='--', linewidth=2,
                    label='True arrival' if j == 0 else None
                )

        # Predicted hits
        for j, t in enumerate(pred_hits):
            print(t)
            ax_top.axvline(
                x=t[1].item(), color='g', linestyle='--', linewidth=2,
                label='Pred arrival' if j == 0 else None
            )

        # Residuals
        pred_ints = [int(t.item()) for t in pred_hits]
        deltas = []
        for p in pred_ints:
            closest_true = min(true_ints, key=lambda t: abs(t - p[1]))
            deltas.append((p[1], p[1] - closest_true))

        pred_ticks, delta_vals = zip(*deltas) if deltas else ([], [])
        ax_bottom.axhline(0, color='r', linestyle='-', linewidth=1, label='True Time')
        ax_bottom.scatter(pred_ticks, delta_vals, color='g', marker='o')
        ax_bottom.set_ylabel("Δ (Pred - Closest Hit)", fontsize=11)
        if delta_vals:
            range_lim = max(abs(np.min(delta_vals)), abs(np.max(delta_vals)))
        else:
            range_lim = 1
        ax_bottom.set_ylim(-range_lim - 0.25, range_lim + 0.25)
        ax_bottom.grid()
        ax_bottom.set_xlabel("Tick Index (1 ns resolution)", fontsize=11)

        # Legends and labels
        ax_top.legend()
        ax_top.set_ylabel("ADC", fontsize=11)
        ax_bottom.legend()

        # Formatting
        ax_top.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
        for ax in [ax_top, ax_bottom]:
            ax.tick_params(axis='both', which='major', labelsize=10)

    for idx, (name, pred_hits) in enumerate(pred_hits_dict.items()):
        row = idx // n_cols
        col = idx % n_cols
        ax_top = fig.add_subplot(gs[2*row, col])
        ax_bottom = fig.add_subplot(gs[2*row + 1, col], sharex=ax_top)
        plot_one(ax_top, ax_bottom, pred_hits, f"{name}: Waveform + Residuals")

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        print(f"  Figure saved to {save_path}")
    else:
        plt.show()

    plt.close(fig)  # free memory

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    g = torch.Generator()
    g.manual_seed(42)
    train_loader, val_loader, _ = make_wf_dataloaders(DATA_PATH, batch_size=50, val_ratio=0.2, test_ratio=0, generator=g, norm=False)

    # Grab one val batch for plotting
    data, _, hit_times, _, _, _, _ = next(iter(val_loader))
    data = data.to(device)
    wf = data[WAVEFORM_BATCH_ID].unsqueeze(0)
    wf_norm = torch.arcsinh(wf / SCALE_NORM)
    ticks = np.arange(wf.shape[-1])

    config = load_config(CKPT_CONFIG)
    pred_hits_dict = {}

    for run_info in config["checkpoints"]:
        run_name = run_info["name"]
        run_dir_path = run_info["dir_path"]
        model_config = run_info["model"]

        model = ConformerModel(
            mae_masking_ratio=model_config["mae_masking_ratio"],
            num_layers=model_config["num_layers"],
            d_model=model_config["d_model"],
            num_heads=model_config["num_heads"],
            decoder_depth=model_config["decoder_depth"],
            d_decoder_factor=model_config["d_decoder_factor"],
            n_decoder_heads=model_config["n_decoder_heads"],
        ).to(device)

        # Load latest checkpoint
        ckpts = sorted(
            [f for f in os.listdir(run_dir_path)
             if f.startswith("checkpoint_epoch_") and f.endswith(".pth")],
            key=extract_epoch
        )
        latest_ckpt = ckpts[-1]
        epoch = extract_epoch(latest_ckpt)
        print(f"Loading {run_name} | epoch {epoch}")

        checkpoint = torch.load(os.path.join(run_dir_path, latest_ckpt), map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["backbone_state_dict"])
        model.eval()
        for param in model.parameters():
            param.requires_grad = False

        # Train probe, identical to validate_detection
        head = DetectionMLP(d_model=model.d_model).to(device)
        head.train()
        optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
        print(f"  Training probe for {run_name}...")

        PROBE_EPOCHS = 10
        for probe_epoch in range(PROBE_EPOCHS):
            for batch_idx, (data, target, hit_times_batch, _, _, _, _) in enumerate(train_loader):
                data = data.to(device)
                data = torch.arcsinh(data / SCALE_NORM)

                optimizer.zero_grad()
                embeddings = model(data, mode="just_embeddings")
                class_output = head(embeddings)
                loss, _, _ = mined_bce_loss(data, hit_times_batch, class_output, device)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), max_norm=2.0)
                optimizer.step()

            print(f"    Probe epoch {probe_epoch+1}/{PROBE_EPOCHS} | loss: {loss.item():.4f}")

        # Inference on the single waveform
        head.eval()
        with torch.no_grad():
            embeddings = model(wf_norm, mode="just_embeddings")
            logits = head(embeddings)  # [1, 1, 8000]

        pred_hits = get_pred_hits(logits, threshold=DETECTION_THRESHOLD)
        print(f"  {run_name}: {len(pred_hits)} hits detected")
        pred_hits_dict[f"{run_name} (ep{epoch})"] = pred_hits

    plot_residuals_all_models(wf, ticks, hit_times, WAVEFORM_BATCH_ID, pred_hits_dict)

if __name__ == "__main__":
    main()