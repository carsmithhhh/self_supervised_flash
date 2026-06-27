# self_supervised_flash

Self-supervised pretraining for optical-flash detection in LArTPC waveforms. A Conformer
backbone is pretrained on unlabeled waveforms, then finetuned for per-bin flash detection
and photon regression. **Masked Auto-Encoding (MAE) is the preferred pretraining
objective**; DINO and a temporal contrastive loss are also supported but secondary.

The work is organized into three stages — **data production**, **pretraining**, and
**finetuning** — that share one set of model/data modules. This refactor covers the
**pretraining** stage and the shared modules; `data_production/` and `finetuning/` will
be migrated next.

## Layout

```
conformer.py        from-scratch Conformer encoder (relative attention; no torchaudio)
models.py           ConformerModel backbone (MAE / DINO / embeddings / finetuning modes),
                    MAE decoder, DINO head, Detection/Regression/Hybrid heads, token helpers
masking.py          RandomMasking, RandomSpanMasking (exact-count token masking for MAE)
data.py             WaveformDataset, collate, make_dataloaders, slope token-weights
model.py            shim -> models.py    (back-compat for finetuning/ & evaluate/)
data_utils.py       shim -> data.py + masking.py

pretraining/
├── losses.py        mae_reconstruction_loss, dino_loss, temporal_contrastive_loss
├── schedules.py     optimizer/scheduler builders, EMA & teacher-temp schedules
├── probing.py       linear / nonlinear / kNN probes (embedding-quality eval)
├── engine.py        ssl_pretrain(...) — one modular loop for MAE / DINO / contrastive
├── train.py         CLI: train from a YAML config
├── configs/         mae.yaml (default), dino.yaml, contrastive.yaml, hybrid.yaml
├── examples/        01_pretrain_mae, 02_probe_and_tsne, 03_mae_masking_ratio_search
└── archive/         original research scripts (kept for reference)

data_production/ finetuning/ evaluate/ benchmarks/   # unchanged this pass
```

## Install

```bash
pip install -r requirements.txt      # or: pip install -e .
```
On the SDF cluster the dependencies are already in the singularity image.

## Pretrain

```bash
# from the repo root
python pretraining/train.py --config pretraining/configs/mae.yaml
# quick experiment overrides:
python pretraining/train.py --config pretraining/configs/mae.yaml --epochs 5 --no-wandb
```

Swap the config for `dino.yaml`, `contrastive.yaml`, or `hybrid.yaml` to change the
objective. A config sets `model / data / optim / losses / train / wandb`; the `losses`
block toggles `use_mae / use_dino / use_contrastive` and their weights. Paths default to
the SDF cluster — update `data.path` and the checkpoint paths for your environment.

## Key design notes

- **Conformer (`conformer.py`)** — a self-contained encoder (macaron FFN, relative
  multi-head self-attention, conv module), replacing the old `torchaudio` dependency.
  Default shape is deep & narrow: `d_model=144`, `num_layers=12`, `num_heads=6`.
- **Exact-count MAE masking** — `RandomSpanMasking.mask_tokens` masks exactly
  `round(ratio * num_tokens)` tokens per sample, so every sample has the same visible
  length and the encoder runs on a clean rectangular batch (no padding / length masks).
- **Probing as the SSL metric** — `pretraining/probing.py` freezes the backbone and
  classifies token embeddings into 3 classes (background / rising-edge / tail). Higher
  probe accuracy ⇒ better representations. The 3-class `token_labels` are used **only**
  for evaluation, never as a pretraining target.
- **Optional token weighting** — `losses.token_weighting: true` up-weights high-signal
  (steep-slope) tokens in the reconstruction loss; off by default.

## Examples (`pretraining/examples/`)

| Notebook | Shows |
| --- | --- |
| `01_pretrain_mae.ipynb` | Build data + a small MAE model, pretrain a few epochs, view a reconstruction. |
| `02_probe_and_tsne.ipynb` | Load a checkpoint, run linear/nonlinear probes, t-SNE the token embeddings. |
| `03_mae_masking_ratio_search.ipynb` | Sweep the MAE masking ratio and compare probe accuracy. |

## End-to-end check (on the cluster)

```bash
python pretraining/train.py --config pretraining/configs/mae.yaml --epochs 2   # short smoke run
# then run pretraining/examples/01_pretrain_mae.ipynb and 02_probe_and_tsne.ipynb
```
