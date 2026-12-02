"""Seed local RNGs. CUDA reproducibility depends on hardware and operator versions."""

import random

_MAX_SEED = 2**32 - 1


def validate_seed(seed: int) -> None:
    if type(seed) is not int or not 0 <= seed <= _MAX_SEED:
        raise ValueError(f"Seed must be an integer in [0, {_MAX_SEED}]")


def seed_everything(
    seed: int, *, deterministic: bool = False,
    use_numpy: bool = True, use_torch: bool = True,
) -> None:
    """Seed requested backends; an unavailable requested package raises RuntimeError.

    Deterministic mode enables PyTorch's deterministic-algorithm checks and
    disables cuDNN benchmarking. Off mode disables those checks and leaves
    benchmarking off. This cannot guarantee bit-identical results across
    different hardware or library versions. Set CUDA environment requirements
    for the chosen runtime before initializing CUDA.
    """
    validate_seed(seed)
    if use_numpy:
        try:
            import numpy as np
        except ImportError as exc:
            raise RuntimeError("NumPy is required when use_numpy=True") from exc
    if use_torch:
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("PyTorch is required when use_torch=True") from exc

    random.seed(seed)
    if use_numpy:
        np.random.seed(seed)
    if use_torch:
        # manual_seed covers CPU and CUDA generators.
        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(deterministic)
        torch.backends.cudnn.deterministic = deterministic
        torch.backends.cudnn.benchmark = False
