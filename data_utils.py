"""Back-compat shim.

Dataset/collation now live in the shared ``data.py`` and masking in ``masking.py``.
This file re-exports both so existing imports like ``from data_utils import *`` in
``finetuning/`` and ``evaluate/`` keep working. New code should import ``data`` /
``masking`` directly. Removed once those folders are migrated to the shared modules.
"""

from data import *  # noqa: F401,F403
from data import (  # noqa: F401
    WaveformDataset,
    labelled_collate_fn,
    make_dataloaders,
    compute_token_weights,
    slope_weights,
    load_models,
)
from masking import RandomMasking, RandomSpanMasking  # noqa: F401
