"""Per-query, matched-edge feature segment classifier and distance audit."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

PROJECT = Path(__file__).resolve().parents[2]
ROOT = Path("/workspace/uwb-segments-private")
IDS = Path("/workspace/uwb-motif-private/production/source_ids.npz")
CACHE = Path("/workspace/uwb-bit-private/production")
ARMS = ("cross", "same", "endpoint", "shuffled", "native")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def normalize(x):
    x = x.astype(float)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    assert np.all(norm > 0)
    return x / norm


def distances(q, x, groups, audit):
    first, second = [], []
    for person in np.unique(groups):
        lib = x[groups == person]
        if audit:
            dist = cdist(q, lib, metric="sqeuclidean")
        else:
            dist = np.sum(q*q, axis=1)[:,None] + np.sum(lib*lib, axis=1) - 2*(q @ lib.T)
        order = np.argsort(dist, axis=1, kind="stable")[:, :2]
        first.append(lib[order[:, 0]])
        second.append(lib[order[:, 1]])
    a, b = np.stack(first, axis=1), np.stack(second, axis=1)
    query = q[:,None,:]
    nearest = np.sum((query-a)**2, axis=-1).min(1)

    def segment(end):
        v = end - a
        length2 = np.sum(v*v, axis=-1)
        offset = query - a
        dot = np.sum(offset*v, axis=-1)
        t = np.clip(np.divide(dot, length2, out=np.zeros_like(dot), where=length2>0), 0, 1)
        if audit:
            # Expand the quadratic in t instead of forming a projected point.
            d = np.sum(offset*offset, axis=-1) - 2*t*dot + t*t*length2
        else:
            d = np.sum((query - (a + t[...,None]*v))**2, axis=-1)
        return d.min(1)
    return segment(np.roll(b, -1, axis=1)), segment(b), nearest


def run(stage, audit_output="audit"):
    pilot = stage == "pilot"
    audit = stage == "audit"
    out = ROOT / (audit_output if audit else stage)
    out.mkdir(exist_ok=False)
    assert sha(IDS) == "d932f8910326ebf9c114c36e90026e5bf1cf8fdc71233816c9b389dabe3bdc50"
    manifest = json.loads((PROJECT/"results/cloud_20261128_bit_error_dependence/BLIND_AUDIT.json").read_text())
    with np.load(IDS) as refs:
        all_ids, users = refs["ids"], refs["users"]
        assert len(np.unique(all_ids)) == len(all_ids) == 6900
        hashes = {}
        times = {}
        for h in ([1] if pilot else range(1,7)):
            train = ~np.isin(users, (h, h%6+1))
            source = CACHE/f"features{h}.npz"
            assert sha(source) == manifest[h-1]["hashes"]["features"]
            with np.load(source) as z:
                train_ids, who, y = all_ids[train], users[train], refs["labels"][train]
                np.testing.assert_array_equal(train_ids, z["train"])
                np.testing.assert_array_equal(all_ids[users == h%6+1], z["validation"])
                np.testing.assert_array_equal(all_ids[users == h], z["test"])
                start = time.process_time()
                x = normalize(z["train_x"])
                if pilot:
                    ix = np.flatnonzero(who == 3)
                    ix = ix[np.argsort(train_ids[ix])[:96]]
                    q, query_ids, native = x[ix], train_ids[ix], z["train_logits"][ix]
                    keep = who != 3
                    x, train_ids, who, y = x[keep], train_ids[keep], who[keep], y[keep]
                else:
                    q, query_ids, native = normalize(z["test_x"]), z["test"], z["test_logits"]
                order = np.argsort(train_ids)
                x, train_ids, who, y = x[order], train_ids[order], who[order], y[order]
                assert not np.intersect1d(train_ids, query_ids).size
                rng = np.random.default_rng(20261029)
                fake = who.copy()
                for g in range(12):
                    mask = y == g
                    fake[mask] = rng.permutation(who[mask])
                model = dict(train=train_ids, validation=z["validation"], users=who, labels=y,
                             shuffled=fake, input_sha256=np.array(sha(source)))
            fit_cpu = time.process_time()-start
            begin = time.process_time()
            scores = {a:np.empty((len(q),12)) for a in ARMS[:-1]}
            for g in range(12):
                use = y == g
                for j in range(0,len(q),128):
                    sl = slice(j,j+128)
                    cross, same, end = distances(q[sl], x[use], who[use], audit)
                    scores["cross"][sl,g], scores["same"][sl,g], scores["endpoint"][sl,g] = -cross,-same,-end
                    scores["shuffled"][sl,g] = -distances(q[sl], x[use], fake[use], audit)[0]
            scores.update(native=native,test=query_ids)
            times[h] = dict(n=len(q), library=len(x), fit_cpu=fit_cpu, infer_cpu=time.process_time()-begin)
            for name, arrays in ((f"heads{h}.npz", model), (f"blind{h}.npz", scores)):
                if not audit:
                    np.savez_compressed(out/name, **arrays)
                    continue
                prod, replay = ROOT/"production"/name, ROOT/"replay"/name
                with np.load(prod) as a, np.load(replay) as b:
                    assert set(a.files) == set(b.files) == set(arrays)
                    for k,v in arrays.items():
                        np.testing.assert_array_equal(a[k], b[k])
                        if name.startswith("blind") and k in ARMS:
                            np.testing.assert_allclose(a[k],v,rtol=0,atol=1e-10)
                            np.testing.assert_array_equal(a[k].argmax(1),v.argmax(1))
                        else:
                            np.testing.assert_array_equal(a[k],v)
                hashes[name] = sha(prod)
    write(out/"times.json", times)
    if audit:
        write(ROOT/"AUDIT.json", hashes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("pilot", "production", "replay", "audit"))
    parser.add_argument("--audit-output", choices=("audit", "audit_retry"), default="audit")
    args = parser.parse_args()
    run(args.stage, args.audit_output)
