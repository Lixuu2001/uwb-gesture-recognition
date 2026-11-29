"""Non-actuating feedback from leaf posteriors and learned radar distances."""
import numpy as np


def temperature(distance):
    gap = np.diff(np.sort(distance.astype(float), axis=1)[:, :2], axis=1).ravel()
    return float(np.median(gap[gap > 0])) if np.any(gap > 0) else 1.


def posterior(values):
    centered = values - values.max(axis=1, keepdims=True)
    weights = np.exp(centered)
    return weights / weights.sum(axis=1, keepdims=True)


def proposals(classes, logits, distance, scale):
    host = posterior(logits.astype(float))
    detector = posterior(-distance.astype(float) / scale)
    evidence = np.stack([host, detector, (host + detector) / 2])
    family = np.stack([evidence[:, :, classes < 8].sum(2),
                       evidence[:, :, np.isin(classes, [8, 9])].sum(2)], axis=2)
    return family.argmax(2), family.max(2)


def thresholds(scores, silent):
    count = int(silent.sum())
    if not count:
        return np.full(len(scores), np.inf)
    return np.sort(scores[:, silent], axis=1)[:, count - count // 5 - 1]


def attach(ids, silent, names, confidence, cuts):
    online = np.where(silent & (confidence > cuts[:, None]), names, -1)
    matched = np.full(names.shape, -1, dtype=int)
    rows = np.flatnonzero(silent)
    for arm, score in enumerate(confidence):
        picked = rows[np.lexsort((ids[rows], -score[rows]))[:len(rows) // 5]]
        matched[arm, picked] = names[arm, picked]
    always_swipe = np.where(matched[2] >= 0, 0, -1)
    return online, np.vstack([matched, always_swipe])
