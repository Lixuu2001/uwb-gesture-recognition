"""One yes/no alternative for previously accepted, active commands."""
import numpy as np


def _evidence(issued, distances, classes):
    issued = np.asarray(issued)
    classes = np.asarray(classes)
    distances = np.asarray(distances, dtype=float)
    if issued.ndim != 1 or classes.ndim != 1 or distances.shape != (len(issued), len(classes)):
        raise ValueError("Expected one row per issued command and one column per known class.")
    if len(classes) < 2 or len(np.unique(classes)) != len(classes) or not np.isfinite(distances).all():
        raise ValueError("Expected unique known classes and finite distances.")
    assigned = issued[:, None] == classes
    if not assigned.any(1).all() or np.isin(issued, [-1, 11]).any():
        raise ValueError("Pass only issued active commands.")
    nearest = classes[distances.argmin(1)]
    other = np.where(assigned, np.inf, distances).min(1)
    return nearest, distances[assigned] - other


def calibrate(issued, distances, classes):
    """Fit the 10% prompt budget using known validation commands only."""
    _, scores = _evidence(issued, distances, classes)
    if not len(scores):
        return np.inf
    return max(0., float(np.sort(scores)[::-1][len(scores)//10]))


def propose(issued, distances, classes, threshold):
    """Return the suggested ID or -1 when the original command may proceed."""
    if np.isnan(threshold) or threshold < 0:
        raise ValueError("Invalid prompt threshold.")
    nearest, scores = _evidence(issued, distances, classes)
    return np.where((scores > threshold) & (nearest != 11), nearest, -1)


def resolve(issued, proposal, confirmed):
    """Issue the alternative only on explicit yes. No or timeout suppresses it."""
    if proposal == -1:
        return int(issued)
    return int(proposal) if confirmed is True else -1
