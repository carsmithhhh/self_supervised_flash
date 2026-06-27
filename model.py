"""Back-compat shim.

The model architecture now lives in the shared top-level module ``models.py`` (see also
``conformer.py`` and ``masking.py``). This file re-exports it so existing imports like
``from model import *`` in ``finetuning/`` and ``evaluate/`` keep working. New code should
``import models`` directly. Removed once finetuning/ is migrated to the shared modules.
"""

from models import *  # noqa: F401,F403
from models import (  # noqa: F401  (explicit re-export of the public API)
    ConformerModel,
    PositionalEncoding,
    MultiLevelTokenizer,
    DetectionHead,
    RegressionHead,
    HybridHead,
    tokens_to_visible,
    tokens_to_full,
)
