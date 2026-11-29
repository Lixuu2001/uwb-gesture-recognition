"""Run the preregistered single-view fault, preserving the original open-set host."""
import hashlib
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cloud_20261128_early_open"))
from prefix_worker import Host, IDS, RAW, TRAINED, DIR as CACHE, previous, jedan, sha, read, write

OUT = Path("/workspace/uwb-clipped-view")
RESULTS = previous.PROJECT / "results"
CONDITIONS = ("clean", "clipped")
ARMS = ("retain", "targeted", "blind")


def digest(key, i):
    return hashlib.sha256(f"clipping-{key}-v1/{int(i)}".encode()).digest()


def assignment(ids):
    order = sorted(range(len(ids)), key=lambda i: digest("view", ids[i]))
    affected = np.empty(len(ids), int)
    affected[order] = np.arange(len(ids)) % 3
    blind = [int.from_bytes(digest("control", i), "big") % 3 for i in ids]
    return affected, np.array(blind)


def source(h, ids, users):
    people = sorted(set(range(1, 7)) - {h, h % 6 + 1})
    return np.array([i for u in people for i in sorted(ids[users == u],
                     key=lambda i: digest("source", i))[:32]])


def detect(x):
    amplitude = np.abs(x)
    peaks = amplitude.max(axis=(2, 3), keepdims=True)
    occ = ((amplitude == peaks) & (peaks > 0)).mean(axis=(2, 3))
    return np.where(occ.max(1) >= .005, occ.argmax(1), -1), occ


def release_decision(base, z, m):
    pred = base[z.argmax(-1)]
    return np.where((m >= 0) & (pred != 11), pred, -1)


def run(h, raw, ids, users, pilot=False):
    start = time.monotonic(), time.process_time()
    src = source(h, ids, users)
    assert len(src) == 128
    rails = np.median(np.quantile(np.abs(raw[src]), .95, axis=(2, 3)), axis=0).astype(raw.dtype)
    assert np.all(np.isfinite(rails) & (rails > 0))
    host = Host(h)
    query = src if pilot else ids[users == h]
    affected, blind = assignment(query)
    n = len(query)
    z = np.zeros((n, 2, 3, 6), dtype=float)
    m = np.zeros((n, 2, 3), dtype=float)
    flags = np.empty((n, 2), dtype=int)
    occupancy = np.empty((n, 2, 3))
    changed = np.empty(n, dtype=int)
    if not pilot:
        path = CACHE / f"aligned{h}.npz"
        assert sha(path) == read(RESULTS / "cloud_20261128_early_open/AUDIT.json")["members"][path.name]
        with np.load(path) as f:
            np.testing.assert_array_equal(query, f["ids"])
            z[:, 0, 0], m[:, 0, 0] = f["logits"][:, 2], f["margin"][:, 2]
        with np.load(TRAINED / f"case2_held{h}/routing.npz") as f:
            np.testing.assert_array_equal(query, f["test"])
            actions = f["decisions"][0, :, 0]
            np.testing.assert_array_equal(release_decision(host.base, z[:, 0, 0], m[:, 0, 0]),
                                          np.where(actions == 11, -1, actions))
    for j in range(0, n, 32):
        sl = slice(j, min(n, j + 32))
        x = np.array(raw[query[sl]], dtype=np.float32)
        if x.shape[1:] != (3, 90, 189) or not np.isfinite(x).all():
            raise ValueError("invalid input")
        rows = np.arange(len(x))
        fault = affected[sl]
        broken = x.copy()
        limit = rails[fault, None, None]
        broken[rows, fault] = np.clip(x[rows, fault], -limit, limit)
        changed[sl] = (broken[rows, fault] != x[rows, fault]).sum(axis=(1, 2))
        for s, state in enumerate((x, broken)):
            flag, occ = detect(state)
            flags[sl, s], occupancy[sl, s] = flag, occ
            if s or pilot:
                z[sl, s, 0], m[sl, s, 0] = host.checkpoint(state)
            for arm, view in enumerate((flag, blind[sl]), 1):
                z[sl, s, arm], m[sl, s, arm] = z[sl, s, arm-1], m[sl, s, arm-1]
                take = np.flatnonzero((flag >= 0) & ((arm == 1) | (view != flag)))
                if len(take):
                    masked = state[take].copy()
                    masked[np.arange(len(take)), view[take]] = 0
                    z[j+take, s, arm], m[j+take, s, arm] = host.checkpoint(masked)
    assert np.isfinite(z).all() and np.isfinite(m).all() and changed.sum() > 0
    action = release_decision(host.base, z, m)
    np.savez_compressed(OUT / ("pilot.npz" if pilot else f"held{h}.npz"), ids=query,
                        source_ids=src, rails=rails, base=host.base, affected=affected,
                        blind=blind, flags=flags, occupancy=occupancy, changed=changed,
                        logits=z, margin=m, action=action)
    return dict(n=n, modified=int((changed > 0).sum()), clean_flags=int((flags[:,0]>=0).sum()),
                fault_flags=int((flags[:,1]>=0).sum()), wall_s=time.monotonic()-start[0],
                cpu_s=time.process_time()-start[1])


def main():
    import resource
    pilot = sys.argv[1] == "pilot"
    if not pilot and sys.argv[1] != "produce":
        raise ValueError("use pilot or produce")
    resource.setrlimit(resource.RLIMIT_CPU, (1200, 1200))
    OUT.mkdir(mode=0o700, exist_ok=True)
    assert not (OUT / "FREEZE.json").exists()
    pins = read(RESULTS / "cloud_20261129_open_prevalence/FREEZE.json")["pins"]
    assert sha(RAW) == pins["raw"] and sha(IDS) == pins["ids"]
    jedan.init()
    raw = np.load(RAW, mmap_mode="r")
    with np.load(IDS) as f:
        ids, users = f["ids"], f["users"]
    assert len(np.unique(ids)) == len(ids) == 6900 and set(users) == set(range(1, 7))
    if pilot:
        write(OUT / "pilot.json", run(1, raw, ids, users, True))
    else:
        assert read(OUT / "pilot.json")["modified"] > 0
        costs = {str(h): run(h, raw, ids, users) for h in range(1, 7)}
        write(OUT / "production.json", costs)


if __name__ == "__main__":
    main()
