"""Fixed development-only phase screens. Publish no individual records."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.linear_model import RidgeClassifier
from sklearn.preprocessing import StandardScaler

HASH = {'motion': 'f6248752160ce664ba6ed9b7c887c8c27219f2a31a985a04d921c94c570ec952',
        'subj': '5ab32ab59e5b41c05d301b76949f159ddb1e9423a749deb760585a5f19cf9480',
        'y': 'd77b10f0fbda231246e71dfcf0b2f852863af48f80f159aed90f5f9b7c61a8bd'}
ARMS = ('motif_abs', 'motif_signed', 'phase_mean', 'phase_ar')


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def cohort(data, out):
    for name, digest in HASH.items():
        assert sha(data / (name + '.npy')) == digest
    subjects = np.load(data / 'subj.npy')
    ids = np.flatnonzero(np.isin(subjects, np.arange(1, 7)))
    users = subjects[ids]
    y = np.load(data / 'y.npy', mmap_mode='r')[ids]
    keep = ~(((users == 2) & np.isin(y, [10, 11])) | ((users == 6) & (y == 3)))
    ids, users, y = ids[keep], users[keep], y[keep]
    path = out / 'source_ids.npz'
    np.savez_compressed(path, ids=ids, users=users, labels=y)
    assert sha(path) == 'd932f8910326ebf9c114c36e90026e5bf1cf8fdc71233816c9b389dabe3bdc50'
    phase = np.load(data / 'motion.npy', mmap_mode='r')[ids].astype(np.float64)
    assert phase.shape == (6900, 3, 90) and np.isfinite(phase).all()
    return ids, users, y, phase


def dictionary(x, y, ids):
    rng = np.random.default_rng(20261029)
    templates, sources = [], []
    for view in range(3):
        for label in range(12):
            for row in rng.choice(np.flatnonzero(y == label), size=2):
                a = rng.integers(0, 73)
                b = rng.integers(a + 9, 82)
                templates.append([x[row, view, a:a+9], x[row, view, b:b+9]])
                sources.append((ids[row], view, a, b))
    return np.array(templates), np.array(sources)


def ordered_minimum(a, b):
    return (np.minimum.accumulate(a, axis=1)[:, :-9] + b[:, 9:]).min(axis=1)


def motif_features(x, templates):
    chunks = []
    for start in range(0, len(x), 128):
        cols = []
        for v in range(3):
            w = sliding_window_view(x[start:start+128, v], 9, axis=-1).copy()
            bank = templates[v*24:(v+1)*24].reshape(-1, 9)
            d = ((w*w).sum(axis=2, keepdims=True) + (bank*bank).sum(axis=1)
                 - 2 * (w @ bank.T)) / 9
            a, b = d[:, :, ::2], d[:, :, 1::2]
            forward, reverse = ordered_minimum(a, b), ordered_minimum(b, a)
            cols.append(np.stack([a.min(1), b.min(1), np.minimum(forward, reverse),
                                  forward - reverse], axis=-1))
        chunks.append(np.concatenate(cols, axis=1))
    return np.concatenate(chunks)


def ridge_input(features, arm):
    arr = features.copy()
    if arm == 'motif_abs':
        arr[:, :, -1] = np.abs(arr[:, :, -1])
    return arr.reshape(len(arr), -1)


def lag_design(x, with_lags):
    windows = sliding_window_view(x, 4, axis=-1)
    target = windows[..., -1].reshape(len(x), 3, 3, 29)
    design = np.ones((*target.shape, 4 if with_lags else 1))
    if with_lags:
        design[..., 1:] = windows[..., :3].reshape(*target.shape, 3)
    return design, target


def fit_ar(x, y, with_lags):
    coeff, variance = [], []
    for label in range(12):
        design, target = lag_design(x[y == label], with_lags)
        count = len(design) * 29
        gram = np.einsum('nvski,nvskj->vsij', design, design) / count
        rhs = np.einsum('nvski,nvsk->vsi', design, target) / count
        penalty = np.eye(design.shape[-1]) * .001
        penalty[0, 0] = 0
        beta = np.linalg.solve(gram + penalty, rhs[..., None])[..., 0]
        residuals = target - np.einsum('nvski,vsi->nvsk', design, beta)
        coeff.append(beta)
        variance.append(np.maximum((residuals**2).mean(axis=(0, 3)), 1e-6))
    return np.array(coeff), np.array(variance)


def predict_ar(x, beta, var):
    design, target = lag_design(x, beta.shape[-1] > 1)
    scores = []
    for b, v in zip(beta, var):
        residual = target - np.einsum('nvski,vsi->nvsk', design, b)
        scores.append(((residual**2).mean(axis=3)/v + np.log(v)).sum(axis=(1, 2)))
    return np.argmin(scores, axis=0)


def run(data, out):
    out.mkdir(mode=0o700, exist_ok=False)
    ids, users, y, x = cohort(data, out)
    costs = {}
    for h in range(1, 7):
        te, va = users == h, users == h % 6 + 1
        tr = ~(te | va)
        assert len(set(ids[tr]) & set(ids[te])) == 0 and len(set(users[tr])) == 4
        state = dict(train=ids[tr], validation=ids[va], test=ids[te])
        last = (time.monotonic(), time.process_time())

        def mark(stage):
            nonlocal last
            now = (time.monotonic(), time.process_time())
            costs[f'{h}/{stage}'] = dict(wall=now[0]-last[0], cpu=now[1]-last[1])
            last = now

        tpl, src = dictionary(x[tr], y[tr], ids[tr])
        state.update(templates=tpl, sources=src)
        train_features = motif_features(x[tr], tpl)
        mark('motif_shared_fit_features')
        test_features = motif_features(x[te], tpl)
        mark('motif_shared_inference_features')
        for arm in ARMS[:2]:
            features = ridge_input(train_features, arm)
            scaler = StandardScaler().fit(features)
            clf = RidgeClassifier(alpha=1, solver='cholesky').fit(scaler.transform(features), y[tr])
            state.update({arm+'_mean': scaler.mean_, arm+'_scale': scaler.scale_,
                          arm+'_coef': clf.coef_, arm+'_intercept': clf.intercept_,
                          arm+'_classes': clf.classes_})
            mark(arm+'_fit')
            state[arm] = clf.predict(scaler.transform(ridge_input(test_features, arm)))
            mark(arm+'_inference')
        for arm in ARMS[2:]:
            beta, var = fit_ar(x[tr], y[tr], arm == 'phase_ar')
            state.update({arm+'_coef': beta, arm+'_variance': var})
            mark(arm+'_fit')
            state[arm] = predict_ar(x[te], beta, var)
            mark(arm+'_inference')
        np.savez_compressed(out / f'h{h}.npz', **state)
    (out/'costs.json').write_text(json.dumps(costs, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    run(args.data, args.out)
