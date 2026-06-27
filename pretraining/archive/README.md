# Archived pretraining scripts

Original research code, kept for reference. Superseded by the clean pretraining package
one level up; nothing here is needed to pretrain.

- `mae_utils.py`, `dino_utils.py`, `hybrid_utils.py`, `utils.py` — the per-objective
  trainers (each ~200 lines, near-duplicated). Their loss math now lives in
  `pretraining/losses.py`, schedules in `schedules.py`, the probe in `probing.py`, and a
  single modular loop in `pretraining/engine.py::ssl_pretrain`.
- `fully_ssl_pretrain.py` / `fully_ssl_run.py` — the previous modular trainer + launcher;
  replaced by `pretraining/engine.py` + `pretraining/train.py` + `configs/`.
- `hybrid_pretrain2.py`, `vanilla_training.py`, `dino_training.py`, `linear_probe.py` —
  earlier variants.

These imported `torchaudio` and `flash_detection.*`; the refactored code has no such
dependencies.
