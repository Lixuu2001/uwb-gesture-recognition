"""Estimate finite-backlog command error using a simple random audit."""
import numpy as np
from scipy.stats import rankdata, t


def risk_cells(negative_margin, disagreement):
    margin = np.asarray(negative_margin, dtype=float)
    disagreement = np.asarray(disagreement, dtype=float)
    if margin.ndim != 1 or margin.shape != disagreement.shape:
        raise ValueError('Provide one margin and centroid difference per command')
    if not np.isfinite(margin).all() or not np.isfinite(disagreement).all():
        raise ValueError('Nonfinite command score')
    if margin.size == 0:
        return np.array([], dtype=int)
    quartile = np.floor(4 * (rankdata(margin) - 1) / margin.size).astype(int)
    return quartile + 4 * (disagreement > 0)


def fit_tables(cells, errors):
    totals = np.bincount(cells, minlength=8)
    counts = np.bincount(cells, weights=errors, minlength=8)
    pooled = lambda x: x[:4] + x[4:]
    return (1 + counts) / (2 + totals), (1 + pooled(counts)) / (2 + pooled(totals))


def audit_estimate(probabilities, indices, observed_errors):
    """One or more uniform audits. Bounds are approximate 95% t intervals."""
    p = np.asarray(probabilities, dtype=float)
    ix = np.asarray(indices)
    y = np.asarray(observed_errors)
    if p.ndim != 1 or not p.size or not np.all((p >= 0) & (p <= 1)):
        raise ValueError('A nonempty finite queue of probabilities is required')
    if ix.ndim not in (1, 2) or ix.shape != y.shape or not np.issubdtype(ix.dtype, np.integer):
        raise ValueError('Provide matching sampled row indices and error indicators')
    if ix.size == 0 or ix.min() < 0 or ix.max() >= p.size or not np.isin(y, [0, 1]).all():
        raise ValueError('Invalid reviewed command or error indicator')
    if np.any(np.diff(np.sort(ix, axis=-1), axis=-1) == 0):
        raise ValueError('Each audit must sample without replacement')
    n = ix.shape[-1]
    residual = y - p[ix]
    if n == p.size:
        estimate = y.mean(axis=-1)
        return estimate, estimate, estimate
    if n < 2:
        raise ValueError('At least two reviews are needed to estimate sampling variance')
    estimate = p.mean() + residual.mean(axis=-1)
    se = residual.std(ddof=1, axis=-1) * np.sqrt((1 - n/p.size)/n)
    half = t.ppf(.975, n-1) * se
    return estimate, np.maximum(0, estimate-half), np.minimum(1, estimate+half)
