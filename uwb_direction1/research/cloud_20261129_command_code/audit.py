"""Independently replay the closed source screen from the private archive."""
import hashlib
import io
import itertools
import json
import sys
import tarfile
from pathlib import Path

import numpy as np


def audit(folder):
    receipt = json.loads((folder / 'PRIVATE_READBACK.json').read_text())
    archive = folder / receipt['name']
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == receipt['sha256']
    with tarfile.open(archive) as tar:
        files = {name: tar.extractfile(name).read() for name in tar.getnames()}
    manifest = json.loads(files.pop('freeze.json'))
    assert {k: hashlib.sha256(v).hexdigest() for k, v in files.items()} == manifest['members']
    for name, digest in manifest['code'].items():
        assert hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() == digest
    screen = json.loads(files['SCREEN.json'])
    maps = json.loads(files['source/maps.json'])
    with np.load(io.BytesIO(files['source/source.npz'])) as fit, np.load(io.BytesIO(files['source/audit.npz'])) as evaluation:
        assert set(fit['persons']) == {4, 5, 6}
        assert set(fit['ids']).isdisjoint(evaluation['ids'])
        classes = fit['categories'].tolist()
        # Reconstruct probabilities from individual outcomes, with silence in the denominator.
        rows = []
        for gesture in classes:
            rates = []
            for person in sorted(set(fit['persons'])):
                subset = fit['pred'][(fit['persons'] == person) & (fit['truth'] == gesture)]
                if len(subset):
                    rates.append([(np.count_nonzero(subset == k) + 0.5) / (len(subset) + 3) for k in classes])
            rows.append(np.mean(rates, axis=0))
        np.testing.assert_array_equal(rows, fit['confusion'])
        p = np.array(rows)
        indices = range(len(classes))
        def value(a):
            correct = np.mean([p[t,t] * p[a[t],a[t]] for t in indices])
            false = np.mean([sum(p[t,k] * p[t,a[k]] for k in indices) for t in indices])
            return correct - false
        for key, candidates in (
            ('designed', [a for a in itertools.permutations(indices) if all(i != j for i,j in enumerate(a))]),
            ('delimiter', [(i,)*len(classes) for i in indices])
        ):
            chosen = tuple(classes.index(k) for k in maps[key])
            assert chosen in candidates
            assert abs(value(chosen) - max(map(value, candidates))) < 1e-12
        idx = dict(zip(evaluation['ids'], evaluation['pred']))
        actual = dict(zip(evaluation['ids'], evaluation['labels']))
        for arm, target in maps.items():
            mapping = dict(zip(classes, target))
            def release(i, j):
                k = idx[i]
                return k if k in mapping and idx[j] == mapping[k] else -1
            stats = screen['arms'][arm]
            anchors, seconds = evaluation['anchors'], evaluation[arm]
            assert set(anchors).isdisjoint(seconds) and len(set(seconds)) == len(seconds)
            outputs = np.array([release(i,j) for i,j in zip(anchors,seconds)])
            truth = np.array([actual[i] for i in anchors])
            assert all(actual[j] == mapping[t] for t,j in zip(truth,seconds))
            assert stats['correct_common'] == sum(outputs == truth)
            assert stats['wrong_common'] == sum((outputs >= 0) & (outputs != truth))
            for scenario in ('same_unknown','different_unknown','unknown_known','idle'):
                pairs = evaluation[scenario]
                assert len(set(pairs.flat)) == pairs.size
                assert stats[scenario]['n'] == len(pairs)
                assert stats[scenario]['issued'] == sum(release(i,j) >= 0 for i,j in pairs)
    arms = screen['arms']
    passed = (screen['common'] == screen['anchors'] and arms['designed']['known_rate'] >= 0.4
              and arms['designed']['same_unknown']['rate'] < arms['repeat']['same_unknown']['rate'])
    assert passed == screen['pass_screen'] == False
    print('Source-only closure verified for all four dispatch policies.')


if __name__ == '__main__':
    audit(Path(sys.argv[1]))
