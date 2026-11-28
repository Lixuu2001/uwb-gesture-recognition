"""Five fixed open-set partitions crossed with six held-out people."""
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / 'original/project'))
from config import OSR_TEST_CASES

ROOT = Path('/workspace/uwb-open-person-support')
IDS = Path('/workspace/uwb-motif-private/production/source_ids.npz')
BANK = Path('/workspace/uwb-centered-inverse/production/features.npz')
ARMS = ['osnn', 'person', 'second_sample', 'shuffle', 'absolute']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def load():
    assert sha(IDS) == 'd932f8910326ebf9c114c36e90026e5bf1cf8fdc71233816c9b389dabe3bdc50'
    assert sha(BANK) == 'e6e9f60823c657928a7f663fa1c425b424dc667eb9257bd1dbc1c69c606a7432'
    with np.load(IDS) as src, np.load(BANK) as bank:
        ids, users, labels = (src[k] for k in ['ids', 'users', 'labels'])
        np.testing.assert_array_equal(ids, bank['ids'])
        x = bank['center'].reshape(len(ids), 126)
    assert len(np.unique(ids)) == 6900 and set(users) == set(range(1, 7))
    return ids, users, labels, x


def scores(q, ref, label, person, pseudo):
    # Bounded per-query batch. Shared nearest-neighbor decisions for all scores.
    ref_sq = (ref * ref).sum(1)
    preds, output = [], []
    for block in np.array_split(q, math.ceil(len(q) / 128)):
        squared = (block * block).sum(1)[:, None] + ref_sq - 2 * block @ ref.T
        dist = np.sqrt(np.maximum(squared, 0))
        pred = label[dist.argmin(1)]
        same = pred[:, None] == label
        rival = np.maximum(np.min(np.where(same, np.inf, dist), axis=1), 1e-12)
        within = np.where(same, dist, np.inf)
        near = np.partition(within, 1, axis=1)[:, :2]
        def second_person(groups):
            minima = np.stack([within[:, groups == p].min(1) for p in np.unique(groups)], axis=1)
            return np.partition(minima, 1, axis=1)[:, 1]
        output.append(-np.column_stack([near[:, 0] / rival, second_person(person) / rival,
                       near[:, 1] / rival, second_person(pseudo) / rival, near[:, 0]]))
        preds.append(pred)
    return np.concatenate(preds), np.concatenate(output)


def run(phase):
    start, cpu = time.monotonic(), time.process_time()
    dest = ROOT / phase
    dest.mkdir(parents=True, exist_ok=False)
    ids, users, labels, x = load()
    for case, split in enumerate(OSR_TEST_CASES, 1):
        known = split['known']
        assert set(known).isdisjoint(split['unknown']) and len(set(known + split['unknown'])) == 12
        for h in range(1, 7):
            val = h % 6 + 1
            tr = np.flatnonzero(~np.isin(users, [h, val]) & np.isin(labels, known))
            ca = np.flatnonzero((users == val) & np.isin(labels, known))
            te = np.flatnonzero(users == h)
            y, group = labels[tr], users[tr]
            pseudo = group.copy()
            rng = np.random.default_rng(20261128 + 100 * case + h)
            for k in known:
                mask = y == k
                assert len(np.unique(group[mask])) >= 2
                pseudo[mask] = rng.permutation(group[mask])
            mean, scale = x[tr].mean(0), np.maximum(1e-8, x[tr].std(0))
            query = np.r_[ca, te]
            pred, conf = scores((x[query]-mean)/scale, (x[tr]-mean)/scale, y, group, pseudo)
            n = len(ca)
            threshold = np.sort(conf[:n], axis=0)[n-math.ceil(.95*n)]
            assert np.isfinite(conf).all() and ((conf[:n] >= threshold).mean(0) >= .95).all()
            np.savez_compressed(dest / f'case{case}_held{h}.npz', train=ids[tr], calibration=ids[ca],
                                test=ids[te], pred=pred[n:], confidence=conf[n:], cal_confidence=conf[:n],
                                threshold=threshold, mean=mean, scale=scale, pseudo=pseudo)
    write(dest/'cost.json', dict(wall=time.monotonic()-start, cpu=time.process_time()-cpu))


def audit():
    ids, users, labels, x = load()
    hashes = {}
    for case, split in enumerate(OSR_TEST_CASES, 1):
        for h in range(1, 7):
            name = f'case{case}_held{h}.npz'
            path = ROOT/'production'/name
            hashes[name] = sha(path)
            assert hashes[name] == sha(ROOT/'replay'/name)
            with np.load(path) as f:
                tr = np.flatnonzero(~np.isin(users, [h, h%6+1]) & np.isin(labels, split['known']))
                ca = np.flatnonzero((users == h%6+1) & np.isin(labels, split['known']))
                te = np.flatnonzero(users == h)
                for k, sel in [('train', tr), ('calibration', ca), ('test', te)]:
                    np.testing.assert_array_equal(f[k], ids[sel])
                y = labels[tr]
                for row in [0, len(te)//2, len(te)-1]:
                    dist = np.linalg.norm((x[tr]-x[te[row]]) / f['scale'], axis=1)
                    pred = y[dist.argmin()]
                    assert pred == f['pred'][row]
                    ind = np.flatnonzero(y == pred)
                    order = ind[np.argsort(dist[ind], kind='stable')]
                    den = max(dist[y != pred].min(), 1e-12)
                    a, b = dist[order[:2]]
                    second = []
                    for group in (users[tr], f['pseudo']):
                        first = group[order[0]]
                        second.append(dist[next(i for i in order if group[i] != first)])
                    target = -np.array([a/den, second[0]/den, b/den, second[1]/den, a])
                    np.testing.assert_allclose(target, f['confidence'][row], atol=1e-9)
    write(ROOT/'audit.json',dict(hashes=hashes, independently_checked_queries=90))


if __name__ == '__main__':
    phase = sys.argv[1]
    if phase == 'audit':
        audit()
    elif phase in ('production', 'replay'):
        run(phase)
    else:
        raise ValueError(phase)
