"""
src/utils/seed.py

Sets all relevant random seeds for reproducibility.
Called at the top of every training/eval script.
"""

from __future__ import annotations

import os
import random

import numpy as np


def set_seed(seed: int) -> None:
    """
    Fix seeds for Python, NumPy, and PyTorch (if installed).

    Note on full determinism:
    -------------------------
    Setting seeds guarantees identical weight-init and data-loading order,
    but CUDA kernels may still introduce non-determinism unless you also set
    torch.backends.cudnn.deterministic = True (which can slow training).
    We do this when cfg['deterministic'] is True.

    Parameters
    ----------
    seed : int
        The seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False  # disable auto-tuner for reproducibility
    except ImportError:
        pass  # torch not installed; will be caught elsewhere
