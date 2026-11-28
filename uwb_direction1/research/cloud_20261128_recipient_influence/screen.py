"""Exact leave-one-record-out changes in ridge loss on two other people."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import rankdata

RAW = Path("/workspace/uwb-range-private/X_clutterremoved.npy")
CELLS = Path("/workspace/uwb-duration-private/production/materials.npz")
PEOPLE = (3, 4, 5, 6)
ARMS = ("influence", "all", "loss", "random")


def clock():
    return np.array((time.monotonic(), time.process_time()))


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def data(pilot):
    with np.load(CELLS) as z:
        ids, u, y = (z[k] for k in ("ids", "people", "labels"))
    assert len(set(ids)) == 880 and set(u) == set(PEOPLE)
    cells = [np.flatnonzero((u == p) & (y == g)) for p in PEOPLE for g in np.unique(y)]
    assert len(cells) == 44 and all(len(c) == 20 for c in cells)
    if pilot:
        rows = np.concatenate([c[:4] for c in cells])
        ids, u, y = ids[rows], u[rows], y[rows]
    raw = np.load(RAW, mmap_mode="r")
    feature = []
    for block in np.array_split(ids, (len(ids)+31)//32):
        power = np.square(raw[block], dtype=np.float64)
        scale = power.mean((2, 3), keepdims=True)
        power = np.divide(power, scale, out=np.zeros_like(power), where=scale > 0)
        bins = power.reshape(-1, 3, 15, 6, 7, 27).mean((3, 5))
        feature.append(np.log1p(bins.transpose(0, 2, 1, 3).reshape(len(block), -1)))
    x = np.column_stack((np.concatenate(feature), np.ones(len(ids))))
    target = np.eye(len(np.unique(y)))[np.searchsorted(np.unique(y), y)]
    return ids, u, y, x, target


def model(x, y, penalty):
    gram = x.T @ x + penalty
    factor = cho_factor(gram)
    return cho_solve(factor, x.T @ y), factor


def loss(x, y, w):
    return float(np.square(x @ w - y).sum(axis=1).mean())


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / den) if den > 1e-14 else 0.


def run_pair(pair, ids, users, labels, features, targets, pilot):
    fit = np.isin(users, pair)
    x, y = features[fit], targets[fit]
    train_ids, fit_u, fit_g = ids[fit], users[fit], labels[fit]
    groups = [np.flatnonzero((fit_u == p) & (fit_g == g)) for p in pair for g in np.unique(labels)]
    recipients = sorted(set(PEOPLE) - set(pair))
    penalty = .1 * len(x) * np.eye(x.shape[1])
    penalty[-1, -1] = 0.
    w, factor = model(x, y, penalty)
    dual = cho_solve(factor, x.T).T
    lev = np.einsum("ij,ij->i", dual, x)
    assert np.all(lev < 1)
    residual = y - x @ w
    own = np.square(residual).sum(axis=1)
    records = dict(train_ids=train_ids, w=w, leverage=lev, train_loss=own)
    effects, audit_err = [], 0.
    for p in recipients:
        test = users == p
        z, t = features[test], targets[test]
        q = z @ dual.T / (1 - lev)
        e = z @ w - t
        # Subtract the rank-one prediction change from the original residual.
        gain = (2 * ((q.T @ e) * residual).sum(axis=1) - (q*q).sum(axis=0) * own) / len(z)
        base = loss(z, t, w)
        for group in groups:
            i = group[0]
            keep = np.arange(len(x)) != i
            direct, _ = model(x[keep], y[keep], penalty)
            audit_err = max(audit_err, abs((base-loss(z, t, direct)) - gain[i]))
        effects.append(gain)
    assert audit_err < 1e-10
    effects = np.stack(effects)
    records["effects"] = effects
    corrs = []
    for group in groups:
        vals = np.column_stack((own[group], lev[group], effects[:, group].T))
        ranked = (rankdata(vals, axis=0) - 1) / (len(group)-1)
        a, b = ranked[:, :2].T
        design = np.column_stack((np.ones(len(a)), a, b, a*b))
        adj = ranked[:, 2:] - design @ np.linalg.lstsq(design, ranked[:, 2:], rcond=None)[0]
        corrs.append([corr(*ranked[:, 2:].T), corr(*adj.T)])
    records["correlations"] = np.asarray(corrs)
    entries = []
    for n, recipient in enumerate(recipients):
        other = recipients[1-n]
        test = users == other
        scored = {}
        for arm in ARMS:
            removed = []
            for group in groups:
                if arm == "all":
                    continue
                if arm == "random":
                    rng = np.random.default_rng([20261029, *pair, fit_u[group[0]], fit_g[group[0]]])
                    ordered = rng.permutation(group[np.argsort(train_ids[group])])
                else:
                    key = effects[n] if arm == "influence" else own
                    ordered = group[np.lexsort((train_ids[group], -key[group]))]
                removed.extend(ordered[:1 if pilot else 2])
            removed = np.array(removed, dtype=int)
            keep = np.ones(len(x), dtype=bool)
            keep[removed] = False
            fit_w = w if arm == "all" else model(x[keep], y[keep], penalty)[0]
            prefix = f"via{recipient}_{arm}_"
            records[prefix+"removed"] = train_ids[removed]
            records[prefix+"weights"] = fit_w
            scored[arm] = loss(features[test], targets[test], fit_w)
        entries.append(dict(selector=recipient, evaluated=other, losses=scored))
    means = np.mean(corrs, axis=0)
    return records, dict(train=list(pair), recipients=recipients, raw=means[0], adjusted=means[1],
                         audit_max_abs=audit_err, entries=entries)


def run(dest, pilot):
    start = clock()
    dest.mkdir(exist_ok=False, parents=True)
    for f, expected in [(RAW, "3004e7a2aa44cb4ffd763a6ef3bf30c85d2b7dc0499140c195c48fa3ed6ce519"),
                        (CELLS, "1be498eecee8adc41a5fb60db64a01da1902c2771727c342d29da1ae894e2624")]:
        with f.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == expected
    begin = clock()
    ids, users, labels, x, y = data(pilot)
    records = dict(ids=ids, users=users, labels=labels, x=x)
    rows = []
    for pair in itertools.combinations(PEOPLE, 2):
        out, row = run_pair(pair, ids, users, labels, x, y, pilot)
        records.update({f"p{pair[0]}{pair[1]}_{k}": val for k, val in out.items()})
        rows.append(row)
        if pilot:
            break
    if not pilot:
        action = {}
        for p in PEOPLE:
            losses = [e["losses"] for row in rows for e in row["entries"] if e["evaluated"] == p]
            assert len(losses) == 3
            action[p] = {a:float(np.mean([v[a]-v["influence"] for v in losses])) for a in ARMS[1:]}
        adjusted = np.array([r["adjusted"] for r in rows])
        gains = np.array([list(d.values()) for d in action.values()])
        passed = adjusted.mean() >= .1 and (adjusted > 0).sum() >= 4 and np.all(
            (gains.mean(axis=0) >= .001) & ((gains > 0).sum(axis=0) >= 3))
        write(dest/"summary.json", dict(pairs=rows, mean_adjusted=float(adjusted.mean()), positive_pairs=int((adjusted>0).sum()),
            by_recipient=action, controls=ARMS[1:], mean_gains=gains.mean(axis=0).tolist(),
            positive_people=(gains>0).sum(axis=0).tolist(), passed=bool(passed)))
        np.savez_compressed(dest/"fits.npz", **records)
    end = clock()
    write(dest/"cost.json",dict(total=(end-start).tolist(), compute=(end-begin).tolist(), numpy=np.__version__))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dest", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    run(args.dest, args.pilot)
