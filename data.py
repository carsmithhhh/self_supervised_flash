"""Dataset, collation, and DataLoader construction for waveform SSL.

A dataset on disk is a pickled dict (``.npy``) with keys ``waveforms`` (N, L),
``arrival_times`` / ``num_photons`` / ``last_phot_arrival`` (ragged per-waveform lists),
and ``token_labels`` (N, L/token_size) giving a 3-class label per token
(0 = background, 1 = rising edge, 2 = tail). The token labels are used only for probe /
kNN *evaluation*, never as a pretraining target.
"""

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset, random_split


class WaveformDataset(Dataset):
    """Waveforms with per-flash metadata and per-token 3-class labels.

    ``__getitem__`` returns the 7-tuple
    ``(waveform, arrival_bin, hit_times, photon_bin, photon_list, last_phot_list, token_labels)``.
    """

    def __init__(self, data):
        max_hits = max(len(arr) for arr in data["arrival_times"])
        arrival_times = self._pad_sequences(data["arrival_times"], max_hits, pad_value=-1)
        nphotons = self._pad_sequences(data["num_photons"], max_hits, pad_value=0)
        latest_photons = self._pad_sequences(data["last_phot_arrival"], max_hits, pad_value=-1)

        waveforms = np.asarray(data["waveforms"])
        if waveforms.ndim == 1:
            waveforms = waveforms[:, None]
        elif waveforms.ndim > 2:
            waveforms = waveforms.reshape(waveforms.shape[0], -1)

        N, L = waveforms.shape
        assert len(arrival_times) == N, "Mismatch between waveforms and arrival_times length"

        arrival_bin = np.zeros((N, L), dtype=np.float32)
        photon_bin = np.zeros((N, L), dtype=np.int32)
        hit_times_list, photon_list, last_phot_list = [], [], []

        for i, times in enumerate(arrival_times):
            if times is None or (isinstance(times, (list, np.ndarray)) and len(times) == 0):
                hit_times_list.append([])
                photon_list.append([])
                continue
            if np.isscalar(times):
                times, photons, last_photons = [times], [nphotons[i]], [latest_photons[i]]
            else:
                times = np.asarray(times).flatten()
                photons = np.asarray(nphotons[i]).flatten()
                last_photons = np.asarray(latest_photons[i]).flatten()

            hit_times_list.append(times)
            photon_list.append(photons)
            last_phot_list.append(last_photons)
            for j, t in enumerate(times):
                t_idx = int(np.clip(t, 0, L - 1))
                arrival_bin[i, t_idx] = 1.0
                photon_bin[i, t_idx] = photons[j]

        self.token_labels = torch.from_numpy(np.array(data["token_labels"])).int()
        self.waveforms = torch.from_numpy(waveforms).float()
        self.arrival_times = torch.from_numpy(arrival_bin).float()
        self.photon_per_times = torch.from_numpy(photon_bin).int()
        self.hit_times_list = hit_times_list
        self.photon_list = photon_list
        self.last_phot_list = last_phot_list

    def __len__(self):
        return self.waveforms.shape[0]

    def __getitem__(self, idx):
        return (
            self.waveforms[idx], self.arrival_times[idx], self.hit_times_list[idx],
            self.photon_per_times[idx], self.photon_list[idx], self.last_phot_list[idx],
            self.token_labels[idx],
        )

    @staticmethod
    def _pad_sequences(seq_list, max_len, pad_value=-1):
        padded = np.full((len(seq_list), max_len), pad_value, dtype=np.int64)
        for i, seq in enumerate(seq_list):
            seq = np.asarray(seq)
            padded[i, : min(len(seq), max_len)] = seq[:max_len]
        return padded


def labelled_collate_fn(norm=True):
    """Build a collate function. ``norm=True`` z-score normalizes each waveform.

    Returns batches of
    ``(waveforms [B,1,L], arrival_times [B,1,L], hit_times, photon_bins [B,1,L],
    photon_list, last_phot_list, token_labels [B,T])``.
    """

    def collate(batch):
        waveforms, arrival_times, hit_times, photon_bins, photon_list, last_phot_list, label_list = zip(*batch)
        waveforms = torch.stack(waveforms, dim=0)
        token_labels = torch.stack(label_list, dim=0)
        if norm:
            waveforms = (waveforms - waveforms.mean(dim=1, keepdim=True)) / (waveforms.std(dim=1, keepdim=True) + 1e-8)
        waveforms = waveforms.unsqueeze(1)
        arrival_times = torch.stack(arrival_times, dim=0).unsqueeze(1)
        photon_bins = torch.stack(photon_bins, dim=0).unsqueeze(1)
        hit_times = [torch.tensor(ht, dtype=torch.float32) for ht in hit_times]
        photon_list = [torch.tensor(pl, dtype=torch.float32) for pl in photon_list]
        last_phot_list = [torch.tensor(lp, dtype=torch.float32) for lp in last_phot_list]
        return waveforms, arrival_times, hit_times, photon_bins, photon_list, last_phot_list, token_labels

    return collate


def slope_weights(z, z0=-3.0, alpha=50.0, beta=2.0):
    """Map robust per-token slope z-scores to loss weights (steep/rising tokens ~ alpha)."""
    return 1.0 + alpha / (1.0 + np.exp(beta * (z - z0)))


def compute_token_weights(waveforms, token_size=10):
    """Per-token loss weights from each token's waveform slope (robust z-score -> :func:`slope_weights`).

    ``waveforms``: ``(N, L)`` array. Returns ``(N, L//token_size)`` float32 weights.
    Optional (off by default) — up-weights high-signal tokens for the reconstruction loss.
    """
    N, L = waveforms.shape
    num_tokens = L // token_size
    tokens = waveforms[:, : num_tokens * token_size].reshape(N, num_tokens, token_size)

    x = np.arange(token_size, dtype=np.float32)
    x_centered = x - x.mean()
    x_denom = np.sum(x_centered ** 2)
    y_centered = tokens - tokens.mean(axis=-1, keepdims=True)
    slopes = (y_centered * x_centered).sum(axis=-1) / x_denom          # (N, num_tokens)

    med = np.median(slopes)
    mad = np.median(np.abs(slopes - med)) + 1e-6
    z = (slopes - med) / mad
    return slope_weights(z).astype(np.float32)


def make_dataloaders(path, batch_size=50, val_ratio=0.1, test_ratio=0.0, seed=42,
                     normalize=False, token_weighting=False, token_size=10, num_workers=5):
    """Load ``path``, split, and return ``(train_loader, val_loader, test_loader)``.

    If ``token_weighting`` is True, ``dataset.token_labels`` is replaced by slope-based
    float weights (see :func:`compute_token_weights`); otherwise the dataset's integer
    3-class token labels are kept (used for probe evaluation).
    """
    full_data = np.load(path, allow_pickle=True)
    full_data = full_data.item() if hasattr(full_data, "item") else full_data
    dataset = WaveformDataset(full_data)

    if token_weighting:
        weights = compute_token_weights(dataset.waveforms.cpu().numpy(), token_size)
        dataset.token_labels = torch.from_numpy(weights).float()

    g = torch.Generator().manual_seed(seed)
    total = len(dataset)
    val_size = int(total * val_ratio)
    test_size = int(total * test_ratio)
    train_ds, val_ds, test_ds = random_split(dataset, [total - val_size - test_size, val_size, test_size], generator=g)

    collate = labelled_collate_fn(normalize)

    def _loader(ds, shuffle):
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=g if shuffle else None,
                          collate_fn=collate, num_workers=num_workers, pin_memory=shuffle)

    return _loader(train_ds, True), _loader(val_ds, False), _loader(test_ds, False)


def load_models(config_path, model_classes, device="cuda"):
    """Instantiate + load trained models listed in a YAML file (``{name: {class,args,checkpoint}}``)."""
    with open(config_path, "r") as f:
        configs = yaml.safe_load(f)
    models = {}
    for name, cfg in configs.items():
        if not isinstance(cfg, dict) or not cfg.get("include", True):
            continue
        model = model_classes[cfg["class"]](**cfg.get("args", {})).to(device)
        checkpoint = torch.load(cfg["checkpoint"], map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        models[name] = [model, cfg.get("reg_loss")]
    return models
