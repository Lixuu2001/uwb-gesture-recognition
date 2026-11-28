"""Matched retrieval of a recording from another radar, within a source gesture."""
from itertools import combinations
from pathlib import Path
import argparse
import hashlib
import json
import time

import numpy as np

RAW = Path('/workspace/uwb-range-private/X_clutterremoved.npy')
CELLS = Path('/workspace/uwb-duration-private/production/materials.npz')
ROOT = Path('/workspace/uwb-cross-radar-events')
ARMS = ('true', 'shifted', 'activity')


def write(path, data):
    with path.open('x') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)


def clock():
    return np.array([time.monotonic(), time.process_time()])


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def extract(raw, ids):
    features, nuisance, profiles = [], [], []
    for idx in ids:
        power = np.square(raw[idx], dtype=np.float64)
        frames = power.mean(axis=2)
        clip = frames.mean(axis=1)
        blocks = power.reshape(3, 9, 10, 7, 27).mean(axis=(2, 4))
        features.append(np.log1p(blocks / np.maximum(clip[:, None, None], 1e-30)).reshape(3, 63))
        nuisance.append(np.column_stack((np.log(np.maximum(clip, 1e-30)),
                                         (frames > 0.5 * frames.max(axis=1, keepdims=True)).mean(axis=1))))
        activity = frames.reshape(3, 9, 10).mean(axis=2)
        profiles.append(activity - activity.mean(axis=1, keepdims=True))
    return np.stack(features), np.stack(nuisance), np.stack(profiles)


def normalize(x):
    lengths = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, lengths, out=np.zeros_like(x), where=lengths > 0)


def whiten(x):
    mean, scale = x.mean(0), x.std(0)
    scale[scale == 0] = 1
    z = (x - mean) / scale
    eig, vec = np.linalg.eigh(z.T @ z / len(z) + .1 * np.eye(z.shape[1]))
    return mean, scale, (vec / np.sqrt(eig)) @ vec.T, z


def fit_pair(x, y):
    mx, sx, wx, zx = whiten(x)
    my, sy, wy, zy = whiten(y)
    u, s, vt = np.linalg.svd(wx @ (zx.T @ zy / len(x)) @ wy)
    return (mx, sx, wx @ u[:, :8]), (my, sy, wy @ vt.T[:, :8]), s[:8]


def project(x, state):
    mean, scale, weights = state
    return normalize(((x - mean) / scale) @ weights)


def candidate_rows(ids, nuisance):
    """All rows belong to one person, gesture and gallery receiver."""
    scale = nuisance.std(0)
    scale[scale == 0] = 1
    z = nuisance / scale
    pools, distances = [], []
    for i, idx in enumerate(ids):
        others = np.flatnonzero(ids != idx)
        nearest = others[np.lexsort((ids[others], abs(ids[others] - idx)))[:8]]
        d = np.linalg.norm(z[nearest] - z[i], axis=1)
        order = np.lexsort((ids[nearest], d))
        pools.append(np.r_[i, nearest[order[:3]]])
        distances.append([d[order[:3]].mean(), d.mean()])
    return np.stack(pools), np.stack(distances)


def credits(scores):
    ties = scores == scores.max(axis=-1, keepdims=True)
    return ties[..., 0] / ties.sum(axis=-1)


def run(phase):
    root = ROOT / phase
    root.mkdir(exist_ok=False, parents=True)
    start = clock()
    assert sha(RAW) == '3004e7a2aa44cb4ffd763a6ef3bf30c85d2b7dc0499140c195c48fa3ed6ce519'
    assert sha(CELLS) == '1be498eecee8adc41a5fb60db64a01da1902c2771727c342d29da1ae894e2624'
    with np.load(CELLS) as mat:
        ids, people, labels = [mat[k] for k in ('ids', 'people', 'labels')]
    keep = labels != 11
    ids, people, labels = ids[keep], people[keep], labels[keep]
    groups = [np.flatnonzero((people == p) & (labels == g)) for p in range(3, 7) for g in np.unique(labels)]
    assert len(groups) == 40 and all(len(g) == 20 for g in groups) and len(np.unique(ids)) == 800
    take = np.concatenate([g[:8] if phase == 'pilot' else g for g in groups])
    ids, people, labels = ids[take], people[take], labels[take]
    groups = [np.flatnonzero((people == p) & (labels == g)) for p in range(3, 7) for g in np.unique(labels)]
    raw = np.load(RAW, mmap_mode='r')
    features, nuisance, profiles = extract(raw, ids)
    activity = normalize(profiles)
    end_extract = clock()
    shifted = np.arange(len(ids))
    source_index = Path('/workspace/uwb-motif-private/production/source_ids.npz')
    assert sha(source_index) == 'd932f8910326ebf9c114c36e90026e5bf1cf8fdc71233816c9b389dabe3bdc50'
    with np.load(source_index) as z:
        source = np.isin(z['users'], [3, 4, 5, 6])
        source_ids, source_people, source_labels = (z[k][source] for k in ('ids', 'users', 'labels'))
    for group in groups:
        order = group[np.argsort(ids[group])]
        all_ids = source_ids[(source_people == people[order[0]]) & (source_labels == labels[order[0]])]
        assert len(all_ids) == 100 and np.all(np.diff(all_ids) == 1)
        assert np.isin(ids[order], all_ids).all()
        shifted[order] = np.roll(order, -1)
    np.testing.assert_array_equal(people[shifted], people)
    np.testing.assert_array_equal(labels[shifted], labels)
    assert np.all(shifted != np.arange(len(ids)))
    models, results = {}, {}
    for p in range(3, 7):
        train = np.flatnonzero(people != p)
        models[f'train{p}'] = ids[train]
        for a, b in combinations(range(3), 2):
            projected = []
            for control, target in [('true', train), ('shifted', shifted[train])]:
                left, right, singular = fit_pair(features[train, a], features[target, b])
                tag = f'{p}_{a}{b}_{control}'
                for j, params in enumerate((left, right)):
                    for key, value in zip(('mean','scale','weights'), params):
                        models[f'{tag}_{j}_{key}'] = value
                models[tag + '_singular'] = singular
                projected.append((project(features[:, a], left), project(features[:, b], right)))
            projected.append((activity[:, a], activity[:, b]))
            for group in groups:
                if people[group[0]] != p:
                    continue
                for reverse in (0, 1):
                    src, dst = (b, a) if reverse else (a, b)
                    local, distances = candidate_rows(ids[group], nuisance[group, dst])
                    candidates = group[local]
                    scores = np.stack([np.einsum('ij,ikj->ik', pair[reverse][group], pair[1-reverse][candidates])
                                       for pair in projected])
                    tag = f'{p}_{labels[group[0]]}_{src}{dst}'
                    results[tag + '_ids'] = ids[candidates]
                    results[tag + '_scores'] = scores
                    results[tag + '_distances'] = distances
    if phase != 'pilot':
        np.savez_compressed(root/'features.npz', ids=ids, people=people, labels=labels, features=features,
                            nuisance=nuisance, profiles=profiles, shifted_ids=ids[shifted])
        np.savez_compressed(root/'models.npz', **models)
        np.savez_compressed(root/'retrieval.npz', **results)
    write(root/'cost.json', dict(total=(clock()-start).tolist(), input_and_extraction=(end_extract-start).tolist()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('pilot', 'production', 'replay'))
    run(parser.parse_args().phase)
