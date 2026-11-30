"""Cross-fitted nearest-convex-hull gesture scores for paired radar views."""
import itertools
import json
from pathlib import Path
import resource
import sys

import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "cloud_20261130_ordered_subspace"))
sys.path.insert(0, str(PROJECT / "tools"))
from geometry import IDS, IDS_SHA, RAW, RAW_SHA, PANEL, PANEL_SHA, clock, sha, save
from recognize import CACHE
from second_order_core import fit_family, score

OUT = Path("/workspace/uwb-shared-hull")
ARMS = ("shared", "independent", "rotated", "uniform", "closest")


def profiles(raw, ids):
    result = np.empty((len(ids), 3, 189))
    for start in range(0, len(ids), 12):
        block = slice(start, start + 12)
        power = np.var(raw[ids[block]].astype(float), axis=2)
        norm = power.sum(-1, keepdims=True)
        assert np.all(norm > 0)
        result[block] = np.sqrt(power / norm)
    return result


def hull(gram, dot, norm):
    """Project onto each affine face, retaining feasible barycentric solutions."""
    best = np.full(len(dot), np.inf)
    for size in range(1, len(gram) + 1):
        for face in itertools.combinations(range(len(gram)), size):
            ix = list(face)
            weights = np.ones((len(dot), size))
            if size > 1:
                base, rest = ix[0], ix[1:]
                metric = gram[np.ix_(rest, rest)] - gram[rest, base][:, None] - gram[base, rest] + gram[base, base]
                rhs = dot[:, rest] - dot[:, [base]] - gram[base, rest] + gram[base, base]
                weights[:, 1:] = rhs @ np.linalg.pinv(metric, hermitian=True)
                weights[:, 0] -= weights[:, 1:].sum(1)
            residual = norm - 2 * (dot[:, ix] * weights).sum(1)
            residual += ((weights @ gram[np.ix_(ix, ix)]) * weights).sum(1)
            best = np.minimum(best, np.where(weights.min(1) >= -1e-10, residual, np.inf))
    return best


def distances(query, templates):
    n = len(templates)
    grams = np.stack([templates[:, v] @ templates[:, v].T for v in range(3)])
    dots = np.stack([query[:, v] @ templates[:, v].T for v in range(3)])
    norms = np.square(query).sum(2).T
    gram, dot, norm = grams.sum(0), dots.sum(0), norms.sum(0)
    rotated = [np.roll(np.arange(n), v) for v in range(3)]
    rotated_gram = sum(grams[v][np.ix_(ix, ix)] for v, ix in enumerate(rotated))
    rotated_dot = sum(dots[v][:, ix] for v, ix in enumerate(rotated))
    return dict(shared=hull(gram, dot, norm),
                independent=sum(hull(g, d, z) for g, d, z in zip(grams, dots, norms)),
                rotated=hull(rotated_gram, rotated_dot, norm),
                uniform=norm - 2 * dot.mean(1) + gram.mean(),
                closest=np.min(norm[:, None] - 2 * dot + gram.diagonal(), axis=1))


def banks(query, cells, donors):
    out = {a: np.empty((len(query), 12)) for a in ARMS}
    for k in range(12):
        t = np.stack([cells[u, k] for u in donors if (u, k) in cells])
        d = distances(query, t)
        assert np.all(d["independent"] <= d["shared"] + 1e-8)
        assert np.all(d["shared"] <= np.minimum(d["closest"], d["uniform"]) + 1e-8)
        for a in ARMS:
            out[a][:, k] = -d[a]
    return out


def pilot(raw):
    assert sha(PANEL) == PANEL_SHA
    with np.load(PANEL) as f:
        ids, people, labels = (f[k] for k in ("ids", "people", "labels"))
    ix = np.concatenate([np.sort(ids[(people == u) & (labels == k)])[:2] for u in sorted(set(people)) for k in sorted(set(labels))])
    assert len(ix) == 88
    x = profiles(raw, ix)
    t = x[[0, 22, 44, 66]]
    q = x[1::2]
    d = distances(q, t)
    errors = []
    for row, clip in enumerate(q):
        for arm, refs in (("shared", t), ("rotated", np.stack([np.roll(t[:, v], v, axis=0) for v in range(3)], axis=1))):
            def fun(w):
                return np.square(clip - np.tensordot(w, refs, axes=1)).sum()
            opt = minimize(fun, np.full(4, .25), method="SLSQP", bounds=[(0, 1)] * 4,
                           constraints=[dict(type="eq", fun=lambda w: w.sum() - 1)], options=dict(ftol=1e-12))
            assert opt.success
            errors.append(abs(opt.fun - d[arm][row]))
    assert max(errors) < 1e-8
    return dict(n=len(ix), checks=len(errors), max_error=max(errors))


def fold(h, ids, users, x, pin, mode):
    start = clock()
    train = ~np.isin(users, [h, h % 6 + 1])
    held = users == h
    source = users[train]
    donors = np.unique(source)
    with np.load(IDS) as f:
        y = f["labels"][train]
    xtr = x[train]
    cells = {(u, k): xtr[(source == u) & (y == k)].mean(0) for u in donors for k in np.unique(y[source == u])}
    tr = {a: np.empty((len(y), 12)) for a in ARMS}
    for u in donors:
        mask = source == u
        partial = banks(xtr[mask], cells, donors[donors != u])
        for a in ARMS:
            tr[a][mask] = partial[a]
    fit_templates = clock()
    te = banks(x[held], cells, donors)
    matched = clock()
    path = CACHE / f"features{h}.npz"
    assert sha(path) == pin
    with np.load(path) as f:
        for key, mask in (("train", train), ("validation", users == h % 6 + 1), ("test", held)):
            np.testing.assert_equal(ids[mask], f[key])
        gx, gq = f["train_x"], f["test_x"]
        state = dict(train=ids[train], test=ids[held], validation=f["validation"], native=f["test_logits"],
                     cell_keys=np.array(list(cells)), templates=np.stack(list(cells.values())))
    head_cost = {}
    for a in (*ARMS, "gap"):
        begin = clock()
        design = gx if a == "gap" else np.column_stack((gx, tr[a]))
        q = gq if a == "gap" else np.column_stack((gq, te[a]))
        mean, scale, bias, weights = fit_family(design.astype(float), y, source, [.1])
        fitted = clock()
        state[a] = score(q, mean, scale, bias, weights[0])
        head_cost[a] = dict(fit=(fitted-begin).tolist(), infer=(clock()-fitted).tolist())
        for k, val in zip(("mean", "scale", "bias", "coef"), (mean, scale, bias, weights[0])):
            state[a+"_"+k] = val
        if a in tr:
            state[a+"_train"], state[a+"_test"] = tr[a], te[a]
    assert all(np.isfinite(z).all() for z in state.values())
    dest = OUT / f"held{h}.npz"
    if mode == "production":
        with dest.open("xb") as f:
            np.savez_compressed(f, **state)
    else:
        with np.load(dest) as f:
            assert set(state) == set(f.files)
            for k, z in state.items():
                np.testing.assert_equal(z, f[k])
    return dict(template_and_crossfit=(fit_templates-start).tolist(), held_match=(matched-fit_templates).tolist(),
                heads=head_cost, elapsed=(clock()-start).tolist(), cache_sha=pin)


def run(mode):
    assert mode in ("pilot", "production", "replay")
    resource.setrlimit(resource.RLIMIT_CPU, (600, 600))
    start = clock()
    OUT.mkdir(exist_ok=True, mode=0o700)
    assert sha(RAW) == RAW_SHA and sha(IDS) == IDS_SHA
    raw = np.load(RAW, mmap_mode="r")
    if mode == "pilot":
        result = pilot(raw)
    else:
        assert (OUT / "pilot.json").exists() and not (OUT / "freeze.json").exists()
        (OUT / (mode+".lock")).touch(exist_ok=False)
        with np.load(IDS) as f:
            ids, users = f["ids"], f["users"]
        assert len(set(ids)) == 6900 and set(users) == set(range(1, 7))
        x = profiles(raw, ids)
        extracted = clock()
        pins = json.loads((PROJECT / "results/cloud_20261128_bit_error_dependence/BLIND_AUDIT.json").read_text())
        result = dict(extract_including_checks=(extracted-start).tolist(), folds={})
        for h in range(1, 7):
            result["folds"][h] = fold(h, ids, users, x, pins[h-1]["hashes"]["features"], mode)
    result["wall_cpu"] = (clock()-start).tolist()
    assert max(result["wall_cpu"]) < 600
    save(OUT / (mode+".json"), result)


if __name__ == "__main__":
    run(sys.argv[1])
