"""Source-only transfer of signed X4 echoes with paired exemplar dictionaries."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

RAW = Path("/workspace/uwb-range-private/X_clutterremoved.npy")
CELLS = Path("/workspace/uwb-duration-private/production/materials.npz")
BANDS = (slice(32, 72), slice(117, 157))
ARMS = ("omp3", "omp1", "pcr3", "deranged", "zero")


def tick():
    return np.array([time.monotonic(), time.process_time()])


def save(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def norm_sq(x):
    return np.einsum("ij,ij->i", x, x)


def delayed_target(ids, labels, people):
    swap = np.arange(len(ids))
    for user in np.unique(people):
        for label in np.unique(labels):
            ix = np.flatnonzero((people == user) & (labels == label))
            ix = ix[np.argsort(ids[ix])]
            swap[ix] = np.roll(ix, 1)
    assert np.all(swap != np.arange(len(ids))) and np.array_equal(np.sort(swap), np.arange(len(ids)))
    return swap


def sparse_fit(x, q, gram):
    cross = q @ x.T
    correlations = cross.copy()
    selected = np.empty((len(q), 3), dtype=int)
    row = np.arange(len(q))[:, None]
    for k in range(3):
        idx = selected[:, :k + 1]
        idx[:, k] = np.argmax(np.abs(correlations), axis=1)
        local = gram[idx[:, :, None], idx[:, None, :]]
        rhs = cross[row, idx]
        # Restricted normal equations. Detect degeneracy before solving.
        if np.min(np.linalg.eigvalsh(local)) < 1e-10:
            raise ValueError("Degenerate observed dictionary subset")
        coef = np.linalg.solve(local, rhs[:, :, None])[:, :, 0]
        if k == 0:
            first = coef.copy()
        if k < 2:
            correlations = cross - np.einsum("nk,nkd->nd", coef, gram[idx])
            correlations[row, idx] = 0
    return selected, coef, first


def project(weights, atoms, selected):
    return np.einsum("nk,nkd->nd", weights, atoms[selected])


def fold(visible, hidden, ids, people, labels, held):
    src, test = np.flatnonzero(people != held), np.flatnonzero(people == held)
    assert not np.intersect1d(ids[src], ids[test]).size
    scale = np.sqrt(norm_sq(visible))
    if np.any(scale <= 0):
        raise ValueError("No visible energy")
    x, q = visible[src] / scale[src, None], visible[test] / scale[test, None]
    y = hidden[src] / scale[src, None]
    perm = delayed_target(ids[src], labels[src], people[src])
    gram = x @ x.T
    idx, coef, first = sparse_fit(x, q, gram)
    eig, u = eigh(gram, subset_by_index=[len(src) - 3, len(src) - 1])
    assert eig.min() > 0
    # PCA scores from the thin dual decomposition X=USV^T.
    left = ((q @ x.T @ u) / eig) @ u.T
    pred = [project(coef, y, idx), project(first, y, idx[:, :1]), left @ y,
            project(coef, hidden[src][perm] / scale[src, None], idx)]
    energy = norm_sq(hidden[test])
    error = np.stack([norm_sq(hidden[test] - p * scale[test, None]) for p in pred] + [energy], axis=-1)
    # First query by an independent explicit residual and direct least squares.
    residual = q[0].copy()
    active = []
    for _ in range(3):
        score = np.abs(x @ residual)
        score[active] = -1
        active.append(np.argmax(score))
        beta = np.linalg.lstsq(x[active].T, q[0], rcond=None)[0]
        residual = q[0] - beta @ x[active]
    np.testing.assert_array_equal(active, idx[0])
    np.testing.assert_allclose(beta @ y[active], pred[0][0], atol=1e-10, rtol=1e-9)
    assert np.isfinite(error).all() and np.all(energy > 0)
    return dict(train=ids[src], test=ids[test], selected=ids[src][idx], coef=coef,
                first_coef=first, swap=ids[src][perm], pcr_u=u, pcr_eigen=eig, error=error)


def run(dest, pilot):
    dest.mkdir(exist_ok=False, parents=True)
    start = tick()
    for f, expected in [(RAW, "3004e7a2aa44cb4ffd763a6ef3bf30c85d2b7dc0499140c195c48fa3ed6ce519"),
                        (CELLS, "1be498eecee8adc41a5fb60db64a01da1902c2771727c342d29da1ae894e2624")]:
        with f.open("rb") as handle:
            assert hashlib.file_digest(handle, "sha256").hexdigest() == expected
    with np.load(CELLS) as z:
        ids, people, labels = (z[k] for k in ("ids", "people", "labels"))
    assert len(np.unique(ids)) == 880 and set(people) == {3, 4, 5, 6}
    groups = [np.flatnonzero((people == p) & (labels == g)) for p in np.unique(people) for g in np.unique(labels)]
    assert len(groups) == 44 and all(len(group) == 20 for group in groups)
    if pilot:
        keep = np.concatenate([group[:4] for group in groups])
        ids, people, labels = ids[keep], people[keep], labels[keep]
    raw = np.load(RAW, mmap_mode="r")
    begin = tick()
    results = {p: [] for p in range(3, 7)}
    records = dict(ids=ids, people=people, labels=labels)
    for view in range(1 if pilot else 3):
        bands = []
        for sl in BANDS:
            a = np.asarray(raw[ids, view, :, sl], dtype=np.float64)
            bands.append((a - a.mean(axis=1, keepdims=True)).reshape(len(ids), -1))
        for direction in range(1 if pilot else 2):
            for p in results:
                row = fold(bands[direction], bands[1-direction], ids, people, labels, p)
                key = f"v{view}_d{direction}_h{p}_"
                records.update({key+k: v for k, v in row.items()})
                errors = row["error"]
                for g in np.unique(labels):
                    ix = labels[people == p] == g
                    total = errors[ix].sum(axis=0)
                    results[p].append(total / total[-1])
    if not pilot:
        means = np.array([np.mean(v, axis=0) for v in results.values()])
        diff = means[:, 1:] - means[:, :1]
        save(dest/"summary.json", dict(people=list(results), arms=ARMS, person_nmse=means.tolist(),
             mean_nmse=means.mean(axis=0).tolist(), control_minus_omp3=diff.tolist(),
             mean_differences=diff.mean(axis=0).tolist(), wins=(diff > 0).sum(axis=0).tolist(),
             passed=bool(np.all((diff.mean(axis=0) >= .01) & ((diff > 0).sum(axis=0) >= 3)))))
        np.savez_compressed(dest/"fits.npz", **records)
    end = tick()
    save(dest/"cost.json", dict(wall_cpu_seconds=(end-start).tolist(), compute=(end-begin).tolist(),
                                 numpy=np.__version__))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dest", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    run(args.dest, args.pilot)
