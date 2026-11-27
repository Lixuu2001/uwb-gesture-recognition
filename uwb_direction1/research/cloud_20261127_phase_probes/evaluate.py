"""Audit both independent fits and the role map, then score the full cohort once."""
import argparse
import json
from pathlib import Path

import numpy as np
from run import ARMS, sha


def audit(root):
    prod, replay = root/'production', root/'replay'
    expected = 'd932f8910326ebf9c114c36e90026e5bf1cf8fdc71233816c9b389dabe3bdc50'
    assert sha(prod/'source_ids.npz') == sha(replay/'source_ids.npz') == expected
    with np.load(prod/'source_ids.npz') as source:
        ids, users = source['ids'], source['users']
    files = {}
    for h in range(1, 7):
        name = f'h{h}.npz'
        with np.load(prod/name) as a, np.load(replay/name) as b:
            assert set(a.files) == set(b.files)
            for key in a.files:
                np.testing.assert_array_equal(a[key], b[key], strict=True)
                assert np.isfinite(a[key]).all()
            masks = {'test': users == h, 'validation': users == h%6+1,
                     'train': ~np.isin(users, [h, h%6+1])}
            for role, mask in masks.items():
                np.testing.assert_array_equal(a[role], ids[mask])
            assert np.isin(a['sources'][:, 0], a['train']).all()
            for arm in ARMS:
                assert a[arm].shape == a['test'].shape and np.isin(a[arm], np.arange(12)).all()
        files[name] = [sha(prod/name), sha(replay/name)]
    return files


def metrics(y, pred):
    count = np.bincount(y, minlength=12)
    correct = np.bincount(y[y == pred], minlength=12)
    recall = [float(k/n) if n else None for k, n in zip(correct, count)]
    return dict(accuracy=float(np.mean(y == pred)), support=count.tolist(), recall=recall,
                present_class_macro=float(np.mean([v for v in recall if v is not None])))


def compare(a, b):
    delta = np.asarray(a) - np.asarray(b)
    wins = int(sum(delta > 1e-12))
    return dict(delta_pp=(delta*100).tolist(), mean_pp=float(delta.mean()*100),
                wins=wins, ties=int(sum(abs(delta) <= 1e-12)), worst_pp=float(delta.min()*100),
                gate=bool(delta.mean() >= .005-1e-12 and wins >= 4 and delta.min() >= -.02-1e-12))


def score(root):
    prod = root/'production'
    reference = Path(__file__).resolve().parents[2]/'results/cloud_20261108_swad_loso6_final_result/SUMMARY.json'
    base = json.loads(reference.read_text())['all_predeclared_arm_rows']
    files = audit(root)
    with np.load(prod/'source_ids.npz') as z:
        users, y = z['users'], z['labels']
    (root/'score_once.lock').touch(exist_ok=False)
    rows = []
    for h in range(1, 7):
        with np.load(prod/f'h{h}.npz') as z:
            rows.append({arm: metrics(y[users == h], z[arm]) for arm in ARMS})
        assert base[h-1]['held'] == h
        assert rows[-1][ARMS[0]]['support'] == base[h-1]['baseline']['class_support']
    acc = {arm: [row[arm]['accuracy'] for row in rows] for arm in ARMS}
    gap = [row['baseline']['accuracy'] for row in base]
    pairs = {}
    for control, arm in zip(ARMS[::2], ARMS[1::2]):
        pairs[arm] = {'ablation': compare(acc[arm], acc[control]), 'gap64': compare(acc[arm], gap)}
        pairs[arm]['continue'] = all(pairs[arm][k]['gate'] for k in ('ablation','gap64'))
    result = dict(rows_in_held_order=rows, paired=pairs, reference_sha256=sha(reference),
                  equal_user_mean={k:float(np.mean(v)) for k,v in acc.items()},
                  worst_user={k:float(np.min(v)) for k,v in acc.items()}, audited_fold_hashes=files)
    (root/'SUMMARY.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['audit','score'])
    p.add_argument('root', type=Path)
    args = p.parse_args()
    if args.action == 'score':
        score(args.root)
    else:
        print(json.dumps(audit(args.root)))
