"""Extra acceptance gate for the active class proposed by the nearest centroid."""
import numpy as np


def confidence(components, center, scale):
    """Columns are confidence of the original head, proposed head and nearest centroid."""
    x = np.asarray(components, dtype=float)
    if x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all():
        raise ValueError("Expected three finite confidence columns.")
    r,p,d = ((x-center)/scale).T
    return np.column_stack((r+d,p+d,d,p,r))


def fit(validation):
    if not len(validation):
        raise ValueError("No eligible known validation commands.")
    lo, center, hi = np.quantile(validation,[.25,.5,.75],axis=0)
    scale = np.maximum(hi-lo,1e-8)
    scores = confidence(validation,center,scale)
    idx = len(scores)-int(np.ceil(.95*len(scores)))
    return center,scale,np.sort(scores,axis=0)[idx]


def decide(components, calibration):
    center, scale, cutoff = calibration
    return confidence(components,center,scale) >= cutoff
