"""Three-component quantification from two frozen receiver outputs."""
import numpy as np

ARMS = ('joint', 'margin', 'stacked', 'adjusted', 'raw', 'constant')


def observations(logits, margin):
    shifted = logits.astype(float) - logits.max(axis=1, keepdims=True)
    confidence = 1 / np.exp(shifted).sum(axis=1)
    result = np.column_stack((margin, confidence))
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite receiver output')
    return result


def histogram(rows, cuts):
    a, b = [np.searchsorted(q, x, side='right') for x, q in zip(rows.T, cuts.T)]
    return np.bincount(4*a+b, minlength=16) / len(rows)


def views(joint):
    grid = joint.reshape(*joint.shape[:-1], 4, 4)
    a, b = grid.sum(axis=-1), grid.sum(axis=-2)
    return joint, a, np.concatenate((a, b), axis=-1)


def reference(groups):
    cuts = np.quantile(np.concatenate(groups), [.25, .5, .75], axis=0)
    return cuts, np.stack([histogram(g, cuts) for g in groups]), np.array([(g[:, 0]<0).mean() for g in groups])


def project(y, s):
    # Minimum Euclidean residual on a triangle. Check its plane and three edges.
    direction = s[1:] - s[0]
    tail = np.linalg.lstsq(direction.T, y-s[0], rcond=None)[0]
    plane = np.r_[1-tail.sum(), tail]
    candidates = [plane] if (plane >= 0).all() else []
    for i, j in ((0,1), (0,2), (1,2)):
        edge = s[j]-s[i]
        norm = edge @ edge
        alpha = np.clip((y-s[i]) @ edge / norm, 0, 1) if norm else 0.
        weights = np.zeros(3)
        weights[i], weights[j] = 1-alpha, alpha
        candidates.append(weights)
    w = np.asarray(candidates)
    return w[np.argmin(((w@s-y)**2).sum(axis=1))]


def estimate(rows, cuts, components, rejection):
    ys, ss = views(histogram(rows, cuts)), views(components)
    unknown = [project(y, s)[2] for y,s in zip(ys, ss)]
    raw = (rows[:, 0] < 0).mean()
    negative = rejection[:2] @ [.875, .125]
    diff = rejection[2] - negative
    adjusted = np.clip((raw-negative)/diff, 0, 1) if abs(diff)>=1e-8 else raw
    return np.array([*unknown, adjusted, raw, .5])
