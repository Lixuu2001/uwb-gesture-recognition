"""Attach a review priority to active commands already issued by Inspector + JEDAN."""
import numpy as np


def review_priority(issued_ids, centroid_distances, class_ids):
    """Return one priority per issued command. Larger values get earlier review.

    Pass accepted active commands only. Each row of centroid_distances must come
    from the same clip as its issued ID, in the detector's class_ids column order.
    The score is available when the command is issued, queue budgeting happens later.
    """
    issued = np.asarray(issued_ids)
    distances = np.asarray(centroid_distances, dtype=np.float64)
    classes = np.asarray(class_ids)
    if classes.ndim != 1 or len(classes) < 2 or len(np.unique(classes)) != len(classes):
        raise ValueError('At least two distinct detector classes are required.')
    if issued.ndim != 1 or distances.shape != (len(issued), len(classes)):
        raise ValueError('Expected one distance per command and detector class.')
    if not np.isfinite(distances).all():
        raise ValueError('Centroid distances must be finite.')
    assigned = issued[:, None] == classes
    if not assigned.any(axis=1).all() or np.isin(issued, [-1, 11]).any():
        raise ValueError('Only accepted active command IDs from this detector can be reviewed.')
    nearest_other = np.where(assigned, np.inf, distances).min(axis=1)
    return distances[assigned] - nearest_other
