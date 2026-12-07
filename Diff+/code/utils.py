"""Tensor transfer, evaluation workers and skew-symmetric matrices."""

from multiprocessing import Pool

import numpy as np
import torch


def tocuda(data, device=None):
    """Keep the helper name while respecting the model device."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return {key: value.to(device) if isinstance(value, torch.Tensor) else value
            for key, value in data.items()}


def get_pool_result(num_processor, fun, args):
    if not args:
        return []
    with Pool(min(num_processor, len(args))) as pool:
        return pool.map(fun, args)


def np_skew_symmetric(vector):
    zero = np.zeros_like(vector[:, 0])
    return np.stack([
        zero, -vector[:, 2], vector[:, 1],
        vector[:, 2], zero, -vector[:, 0],
        -vector[:, 1], vector[:, 0], zero,
    ], axis=1)


def torch_skew_symmetric(vector):
    zero = torch.zeros_like(vector[:, 0])
    return torch.stack([
        zero, -vector[:, 2], vector[:, 1],
        vector[:, 2], zero, -vector[:, 0],
        -vector[:, 1], vector[:, 0], zero,
    ], dim=1)
