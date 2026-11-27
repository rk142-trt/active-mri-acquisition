"""Seeding. Upstream seeds only the environment's data order, so this seeds the rest."""
import random

import numpy as np


def seed_everything(seed):
    """Seeds python, numpy and torch (including CUDA)."""
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    try:
        import torch
    except ImportError:  # the unit tests run without torch
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
