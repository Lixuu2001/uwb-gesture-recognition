"""Training-only reliability of IAAFT-matched controls for ordinal echo patterns."""
import hashlib
import json
import time
from pathlib import Path

import numpy as np

RAW = Path("/workspace/uwb-range-private/X_clutterremoved.npy")
ROLES = Path("/workspace/uwb-motif-private/production/source_ids.npz")
OUT = Path("/workspace/uwb-ordinal-private")
SEED = 20261029
PEOPLE = [3, 4, 5, 6]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def patterns(traces):
    triples = np.lib.stride_tricks.sliding_window_view(traces, 3, axis=-1)
    a, b, c = np.moveaxis(triples, -1, 0)
    # Lexicographic permutation rank. Earlier time wins a tie.
    code = 2 * ((a > b).astype(int) + (a > c)) + (b > c)
    counts = np.stack([(code == k).mean(-1) for k in range(6)], axis=-1)
    return counts, ((a == b) | (b == c) | (a == c)).sum(-1)


def surrogate(traces, rng):
    original = np.sort(traces, axis=-1)
    spec = np.abs(np.fft.rfft(traces))
    value = rng.permuted(traces, axis=-1)
    for _ in range(64):
        ft = np.fft.rfft(value)
        phase = np.divide(ft, np.abs(ft), out=np.ones_like(ft), where=np.abs(ft) > 0)
        proxy = np.fft.irfft(spec * phase, n=traces.shape[-1])
        order = np.argsort(proxy, axis=-1, kind="stable")
        np.put_along_axis(value, order, original, axis=-1)
    np.testing.assert_array_equal(np.sort(value, axis=-1), original)
    scale = np.linalg.norm(spec[..., 1:], axis=-1)
    error = np.linalg.norm((np.abs(np.fft.rfft(value)) - spec)[..., 1:], axis=-1)
    return value, np.divide(error, scale, out=np.full_like(error, np.nan), where=scale > 0)


def profile(v, users, y, classes):
    rows = np.array([[v[(users == u) & (y == g)].mean(0) for g in classes] for u in PEOPLE])
    flat = (rows - rows.mean(1, keepdims=True)).reshape(4, -1)
    other = (flat.sum(0) - flat) / 3
    return (flat * other).sum(1) / (np.linalg.norm(flat, axis=1) * np.linalg.norm(other, axis=1))


def main():
    started, cpu = time.monotonic(), time.process_time()
    OUT.mkdir(mode=0o700, exist_ok=False)
    assert sha(RAW) == "3004e7a2aa44cb4ffd763a6ef3bf30c85d2b7dc0499140c195c48fa3ed6ce519"
    assert sha(ROLES) == "d932f8910326ebf9c114c36e90026e5bf1cf8fdc71233816c9b389dabe3bdc50"
    with np.load(ROLES) as z:
        mask = np.isin(z["users"], PEOPLE)
        ids, users, y = [z[key][mask] for key in ("ids", "users", "labels")]
    classes = sorted(set.intersection(*(set(y[users == u]) for u in PEOPLE)))
    rng = np.random.default_rng(SEED)
    idx = np.concatenate([rng.choice(np.flatnonzero((users == u) & (y == c)), 10, replace=False)
                          for u in PEOPLE for c in classes])
    ids, users, y = ids[idx], users[idx], y[idx]
    raw = np.load(RAW, mmap_mode="r")
    rng = np.random.default_rng(SEED)
    original, controls, errors, ties = [], [], [], []
    for start in range(0, len(ids), 20):
        x = raw[ids[start:start+20]].astype(float)
        traces = (x.reshape(-1, 3, 90, 7, 27)**2).mean(-1).transpose(0, 1, 3, 2)
        obs, tie = patterns(traces)
        original.append(obs)
        ties.append(tie)
        pair, err = [], []
        for _ in range(2):
            fake, e = surrogate(traces, rng)
            pair.append(patterns(fake)[0])
            err.append(e)
        controls.append(np.stack(pair, axis=1))
        errors.append(np.stack(err, axis=1))
    orig, sham, err, ties = map(np.concatenate, (original, controls, errors, ties))
    np.testing.assert_allclose(orig.sum(-1), 1)
    np.testing.assert_allclose(sham.sum(-1), 1)
    finite = np.isfinite(err)
    nonconstant, tie_rate = finite.mean(), ties.mean()/88
    q = np.quantile(err[finite], [0.5, 0.95, 1])
    passed = bool(nonconstant >= 0.99 and tie_rate < 0.01 and q[1] <= 0.10)
    result = dict(n=len(ids), traces=ties.size, replicas=err.size, sorted_amplitudes_exact=True,
                  nonconstant=float(nonconstant), tie_fraction=float(tie_rate), spectral_mismatch_quantiles=q.tolist(),
                  fidelity_passed=passed, profile=None, passed=False)
    if passed:
        v = orig - sham.mean(1)
        shuffled = y.copy()
        rng = np.random.default_rng(SEED)
        for u in PEOPLE:
            shuffled[users == u] = rng.permutation(y[users == u])
        actual, null = [profile(v, users, labels, classes) for labels in (y, shuffled)]
        assert np.isfinite(actual).all() and np.isfinite(null).all()
        result.update(profile=dict(actual=actual.tolist(), shuffled=null.tolist()),
                      passed=bool(actual.mean() >= 0.10 and actual.mean() > null.mean() and sum(actual > 0) >= 3))
    np.savez_compressed(OUT/"source.npz", ids=ids, users=users, classes=y, original=orig, controls=sham,
                        relative_spectral_errors=err, tied_triples=ties)
    result.update(wall=time.monotonic()-started, cpu=time.process_time()-cpu, payload_sha256=sha(OUT/"source.npz"))
    assert max(result["wall"], result["cpu"]) < 120
    (OUT/"RESULT.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
