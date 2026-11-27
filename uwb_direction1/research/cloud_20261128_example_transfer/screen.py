"""Measure conditional variability and foreign-readout margins inside h1 training only."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.special import softmax
from scipy.stats import rankdata

SEED = 20261029
PEOPLE = (3, 4, 5, 6)
PROJECT = Path(__file__).resolve().parents[2]
CACHE = Path("/workspace/uwb-bit-private/production/features1.npz")
ROLES = Path("/workspace/uwb-motif-private/production/source_ids.npz")
OUTPUT = Path("/workspace/uwb-transfer-private")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_records(pilot):
    baseline = PROJECT / "results/cloud_20261128_bit_error_dependence/BLIND_AUDIT.json"
    assert digest(CACHE) == json.loads(baseline.read_text())[0]["hashes"]["features"]
    assert digest(ROLES) == "d932f8910326ebf9c114c36e90026e5bf1cf8fdc71233816c9b389dabe3bdc50"
    with np.load(ROLES) as archive:
        mask = np.isin(archive["users"], PEOPLE)
        ids, who, y = [archive[name][mask] for name in ("ids", "users", "labels")]
    with np.load(CACHE) as cache:
        np.testing.assert_array_equal(ids, cache["train"])
        x = cache["train_x"].astype(np.float64)
    assert len(ids) == len(np.unique(ids)) == len(x) == 4700
    if pilot:
        cells = [np.flatnonzero((who == person) & (y == g)) for person in PEOPLE for g in range(12)]
        pick = np.sort(np.concatenate([cell[np.argsort(ids[cell])[:10]] for cell in cells]))
        ids, who, y, x = ids[pick], who[pick], y[pick], x[pick]
    return ids, who, y, x


def fit(train, labels, query, gold, trajectory):
    mu, scale = train.mean(0), np.maximum(train.std(0), 1e-8)
    x, q = (train - mu) / scale, (query - mu) / scale
    weights = np.zeros((x.shape[1], 12))
    bias = np.zeros(12)
    rng = np.random.default_rng(SEED)
    history = []
    rows = np.arange(len(q))
    for _ in range(32):
        order = rng.permutation(len(x))
        for start in range(0, len(x), 64):
            ix = order[start:start + 64]
            xb = x[ix]
            grad = softmax(xb @ weights + bias, axis=1)
            grad[np.arange(len(ix)), labels[ix]] -= 1
            weights -= 0.03 * (xb.T @ grad / len(ix) + 0.001 * weights)
            bias -= 0.03 * grad.mean(0)
        if trajectory:
            history.append(softmax(q @ weights + bias, axis=1)[rows, gold])
    scores = q @ weights + bias
    true = scores[rows, gold].copy()
    scores[rows, gold] = -np.inf
    margin = true - scores.max(1)
    return np.array(history), margin, dict(mu=mu, scale=scale, weights=weights, bias=bias)


def normed(v):
    centered = v - v.mean()
    n = np.linalg.norm(centered)
    return centered / n if n > 1e-9 else np.zeros_like(v)


def analyze(history, margins, who, labels):
    means, variability = history.mean(0), history.std(0)
    rng = np.random.default_rng(SEED)
    people, cells, nulls = [], [], []
    for person in PEOPLE:
        local = []
        null_cells = []
        for gesture in np.unique(labels[who == person]):
            cell = (who == person) & (labels == gesture)
            vals = [rankdata(a[cell]) for a in (means, variability, margins)]
            mean, var, margin = [normed(v) for v in vals]
            control = np.polynomial.polynomial.polyvander(mean * np.sqrt(cell.sum()), 3)
            observations = np.column_stack((var, margin))
            residual = observations - control @ np.linalg.lstsq(control, observations, rcond=None)[0]
            rv, rm = [normed(v) for v in residual.T]
            order = np.argsort(vals[0], kind="stable")
            permutations = np.tile(rv, (199, 1))
            for block in np.array_split(order, 10):
                permutations[:, block] = rng.permuted(permutations[:, block], axis=1)
            null_cells.append(-permutations @ rm)
            result = dict(gesture=int(gesture), person=person, n=int(cell.sum()),
                          mean_margin_rank_corr=float(mean @ margin), variability_margin_rank_corr=float(var @ margin),
                          directional_partial=float(-rv @ rm), degenerate=bool(not rv.any() or not rm.any() or not mean.any()))
            if result["degenerate"]:
                result["directional_partial"] = 0.0
                null_cells[-1].fill(0)
            cells.append(result)
            local.append(result)
        people.append({key:float(np.mean([r[key] for r in local])) for key in
                       ("mean_margin_rank_corr", "variability_margin_rank_corr", "directional_partial")})
        people[-1]["person"] = person
        nulls.append(np.mean(null_cells, axis=0))
    estimates = [r["directional_partial"] for r in people]
    mean = float(np.mean(estimates))
    null = np.mean(nulls, axis=0)
    cutoff = float(np.quantile(null, 0.95))
    return dict(people=people, cells=cells, n=len(labels), null=null.tolist(), null95=cutoff, mean=mean,
                positive_people=sum(x > 0 for x in estimates), degenerate_cells=sum(r["degenerate"] for r in cells),
                passed=bool(mean >= 0.10 and mean > cutoff and sum(x > 0 for x in estimates) >= 3))


def run(stage):
    out = OUTPUT / stage
    out.mkdir(parents=True, exist_ok=False)
    ids, who, y, x = source_records(stage == "pilot")
    history, margins = np.empty((32,len(y))), np.empty(len(y))
    states = {}
    for person in PEOPLE:
        own = who == person
        for name, take in (("own", own), ("other", ~own)):
            path, margin, model = fit(x[take], y[take], x[own], y[own], name == "own")
            if name == "own":
                history[:, own] = path
            else:
                margins[own] = margin
            states.update({f"{person}_{name}_{k}": v for k, v in model.items()})
    assert np.isfinite(history).all() and np.isfinite(margins).all()
    assert np.all((history >= 0) & (history <= 1))
    np.savez_compressed(out / "state.npz", **states)
    np.savez_compressed(out / "clips.npz", ids=ids, people=who, labels=y, trajectory=history, margin=margins)
    (out / "metrics.json").write_text(json.dumps(analyze(history, margins, who, y), indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("pilot", "production", "replay"))
    run(parser.parse_args().stage)
