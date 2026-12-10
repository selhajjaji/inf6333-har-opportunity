"""Fonctions utilitaires communes au projet."""

import os
import random

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Fixe la graine aléatoire de random, numpy et torch pour la reproductibilité."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # Sans effet sur CPU, mais utile si un GPU (ex. Colab) est utilisé plus tard
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
