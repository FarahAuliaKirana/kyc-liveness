"""Seeding and determinism.

Sources of randomness in a PyTorch run: Python's ``random``, NumPy, torch on
CPU and on CUDA, the DataLoader's shuffling, and each worker's augmentations.
Seeding all of them makes a run repeatable; ``deterministic=True`` also asks
cuDNN / cuBLAS for deterministic kernels, which are a bit slower.
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def seed_everything(seed: int, deterministic: bool = True) -> torch.Generator:
    """Seed every RNG; return the generator to pass to ``DataLoader(generator=...)``."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds all CUDA devices
    if deterministic:
        # cuBLAS needs this workspace setting to be deterministic (must be set
        # before the first cuBLAS call in the process).
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.benchmark = False  # autotuning picks kernels nondeterministically
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.backends.cudnn.benchmark = True  # fastest kernels for fixed input sizes
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def worker_init_fn(worker_id: int) -> None:
    """Give each DataLoader worker its own NumPy / random seed.

    torch seeds each worker as base_seed + worker_id, but NumPy and ``random``
    are not reseeded, so without this every worker can draw the same
    "random" augmentation stream.
    """
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)
