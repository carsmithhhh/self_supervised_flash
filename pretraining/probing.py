"""Embedding-quality probes used to evaluate a (frozen) pretrained backbone.

The backbone is frozen and its per-token embeddings are classified into the 3 token
classes (background / rising-edge / tail). Probe accuracy is the headline SSL metric:
better embeddings -> higher probe accuracy. Two probes are provided:

  * :func:`run_probe`   - train a small linear / nonlinear classifier on embeddings.
  * :func:`run_knn_probe` - parameter-free k-NN vote over normalized embeddings.

Both return ``(overall_accuracy, {class_idx: accuracy})``.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_CLASSES = 3
# Inverse-frequency class weights (bg / rising-edge / tail) for the probe's CE loss.
CLASS_FREQ = torch.tensor([0.53, 0.02, 0.45])


class LinearProbe(nn.Module):
    """Single linear layer mapping token embeddings to class logits."""

    def __init__(self, d_model, num_classes=NUM_CLASSES):
        super().__init__()
        self.fc = nn.Linear(d_model, num_classes)

    def forward(self, x):
        return self.fc(x)


class NonlinearProbe(nn.Module):
    """Two-layer MLP probe (a slightly stronger embedding-quality test)."""

    def __init__(self, d_model, num_classes=NUM_CLASSES):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_model)
        self.fc2 = nn.Linear(d_model, num_classes)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


def _embed(model, data, device, transform):
    data = data.to(device)
    if transform is not None:
        data = transform(data)
    return model(data, mode="just_embeddings")  # [B, T, D]


def _per_class_acc(preds, labels):
    return {
        c: (preds[labels == c] == labels[labels == c]).float().mean().item()
        for c in range(NUM_CLASSES)
        if (labels == c).any()
    }


def run_probe(model, train_loader, val_loader, device, d_model, nonlinear=True,
              epochs=1, lr=1e-3, transform=None):
    """Train a probe on frozen embeddings, return ``(val_acc, per_class_acc)``.

    ``transform`` (e.g. ``lambda x: torch.arcsinh(x / 5)``) must match what pretraining
    used. ``model`` is frozen and switched to ``eval`` here.
    """
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    probe = (NonlinearProbe if nonlinear else LinearProbe)(d_model).to(device)
    optimizer = torch.optim.Adam(probe.parameters(), lr=lr)
    class_w = (1.0 / CLASS_FREQ)
    criterion = nn.CrossEntropyLoss(weight=(class_w / class_w.sum() * NUM_CLASSES).to(device))

    probe.train()
    for _ in range(epochs):
        for data, *_, token_labels in train_loader:
            with torch.no_grad():
                emb = _embed(model, data, device, transform)
            logits = probe(emb).reshape(-1, NUM_CLASSES)
            loss = criterion(logits, token_labels.to(device).reshape(-1).long())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    probe.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for data, *_, token_labels in val_loader:
            emb = _embed(model, data, device, transform)
            all_preds.append(probe(emb).argmax(dim=-1).cpu())
            all_labels.append(token_labels.cpu())
    preds = torch.cat(all_preds).flatten()
    labels = torch.cat(all_labels).flatten()
    return (preds == labels).float().mean().item(), _per_class_acc(preds, labels)


def run_knn_probe(model, val_loader, device, k=20, chunk_size=1000, transform=None):
    """Parameter-free k-NN probe over L2-normalized embeddings. ``(acc, per_class_acc)``."""
    model.eval()
    embs, labels = [], []
    with torch.no_grad():
        for data, *_, token_labels in val_loader:
            emb = _embed(model, data, device, transform)
            embs.append(emb.reshape(-1, emb.size(-1)).cpu())
            labels.append(token_labels.reshape(-1).cpu())
    embs = F.normalize(torch.cat(embs), dim=-1)
    labels = torch.cat(labels)
    N = embs.size(0)

    preds = []
    for start in range(0, N, chunk_size):
        chunk = embs[start:start + chunk_size].to(device)
        sims = chunk @ embs.T.to(device)
        topk = sims.topk(k + 1, dim=-1).indices[:, 1:].cpu()  # drop self
        preds.append(torch.mode(labels[topk], dim=-1).values)
        del chunk, sims
    preds = torch.cat(preds)
    return (preds == labels).float().mean().item(), _per_class_acc(preds, labels)
