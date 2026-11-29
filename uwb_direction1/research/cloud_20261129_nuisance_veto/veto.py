"""Five-shot nuisance veto, conditional on a command already issued by the host."""
import hashlib
import numpy as np


def evidence(positive, negative):
    """Distances have shapes (events, views) and (events, examples, views)."""
    p = positive.astype(np.float64)[:, None, :]
    n = negative.astype(np.float64)
    relative = (p - n) / (p + n + 1e-8)
    return np.stack([np.median(relative, axis=2).max(1), -n.mean(2).min(1),
                     relative.mean(2).max(1), np.median(relative.max(1), axis=1)])


def cutoff(cal):
    if cal.shape[1] == 0:
        return np.full(len(cal), np.inf)
    return np.sort(cal, axis=1)[:, -(cal.shape[1]//50 + 1)]


def decisions(ids, issued, cal_scores, scores, cell, nuisance):
    cuts = cutoff(cal_scores)
    online = scores > cuts[:, None]
    volume = int(online[0].sum())
    matched = np.zeros((6, len(ids)), dtype=bool)
    matched[0] = online[0]
    for i in range(1, 4):
        matched[i, np.lexsort((ids, -scores[i]))[:volume]] = True
    order = sorted(range(len(ids)), key=lambda j: hashlib.sha256(
        f'20261129/nuisance/{cell}/{nuisance}/{ids[j]}'.encode()).digest())
    matched[4, order[:volume]] = True
    for label in np.unique(issued):
        group = [i for i in order if issued[i] == label]
        n = int(online[0, group].sum())
        matched[5, group[:n]] = True
    assert np.all(matched.sum(1) == volume)
    return cuts, online, matched
