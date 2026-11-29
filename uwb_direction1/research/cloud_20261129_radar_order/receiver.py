"""Identify the three receiver ports from unlabeled startup recordings."""
from itertools import permutations

import numpy as np


ORDERS = tuple(permutations(range(3)))


def descriptors(clips):
    x = np.asarray(clips)
    if x.ndim != 4 or x.shape[1:] != (3, 90, 189):
        raise ValueError('Expected three 90-frame, 189-range-bin radar streams')
    power = np.square(x.reshape(-1, 3, 90, 7, 27), dtype=np.float64).mean(axis=(2, 4))
    if not np.isfinite(power).all():
        raise ValueError('Nonfinite radar energy')
    total = np.maximum(power.sum(axis=2, keepdims=True), 1e-30)
    return np.sqrt(power / total), np.log(total)


def port_order(startup_mean, source_mean):
    """Return received port indices in the canonical order expected by the host."""
    costs = [np.square(startup_mean[list(p)] - source_mean).sum() for p in ORDERS]
    return ORDERS[int(np.argmin(costs))]


def restore(clips, ports):
    if tuple(ports) not in ORDERS:
        raise ValueError('Invalid receiver assignment')
    return clips[:, list(ports)]
