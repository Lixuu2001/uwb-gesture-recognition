"""Constrained waveform repairs, applied after the original clipping detector."""
import numpy as np

ARMS = ("retain", "scalar", "shifted", "aligned")


def scalar_levels(calibration, rails):
    levels = np.ones((len(rails), 2), dtype=float)
    for v, rail in enumerate(rails):
        for sign_idx, sign in enumerate((-1, 1)):
            x = sign * calibration[:, v]
            tail = x[x >= rail]
            if tail.size:
                levels[v, sign_idx] = np.clip(tail.mean(dtype=float) / rail, 1, 4)
    return levels


def restore(view, arm, levels):
    rail = np.abs(view).max()
    if rail == 0 or arm == "retain":
        return view.copy()
    normalized = view.astype(float) / rail
    rows, cols = normalized.shape
    shifts = (37 * np.arange(cols)) % rows if arm == "shifted" else np.zeros(cols, int)
    gather = (np.arange(rows)[:, None] - shifts) % rows
    columns = np.arange(cols)
    observed = normalized[gather, columns]
    saturated = np.abs(observed) == 1
    sign = observed[saturated]
    x = observed.copy()
    if arm == "scalar":
        x[saturated] = sign * levels[(sign > 0).astype(int)]
    elif arm in ("aligned", "shifted"):
        for _ in range(6):
            _, vectors = np.linalg.eigh(x @ x.T)
            basis = vectors[:, -8:]
            estimate = basis @ (basis.T @ x)
            x[saturated] = sign * np.clip(sign * estimate[saturated], 1, 4)
    else:
        raise ValueError(arm)
    repaired = view.copy()
    changed = np.abs(view) == rail
    undo = (np.arange(rows)[:, None] + shifts) % rows
    repaired[changed] = (x[undo, columns][changed] * rail).astype(view.dtype)
    return repaired


def repair_recording(event, arm="aligned", levels=None):
    """Return (native-layout recording, flagged radar or -1) from one observed input.

    The caller can pass the recording directly to its frozen recognizer. The bypass
    returns the input array by reference. Only the supervised scalar arm needs levels.
    """
    event = np.asarray(event)
    if event.shape != (3, 90, 189) or not np.issubdtype(event.dtype, np.floating):
        raise ValueError("expected one floating-point 3 x 90 x 189 recording")
    if arm not in ARMS or not np.isfinite(event).all():
        raise ValueError("unknown repair policy or nonfinite input")
    peaks = np.abs(event)
    maximum = peaks.max(axis=(1, 2), keepdims=True)
    occupancy = ((peaks == maximum) & (maximum > 0)).mean(axis=(1, 2))
    flagged = int(np.argmax(occupancy))
    if occupancy[flagged] < .005:
        return event, -1
    if arm == "retain":
        return event, flagged
    if arm == "scalar" and (levels is None or np.shape(levels) != (3, 2)):
        raise ValueError("the scalar control requires three pairs of source levels")
    out = event.copy()
    out[flagged] = restore(event[flagged], arm, levels[flagged] if arm=="scalar" else None)
    return out, flagged
