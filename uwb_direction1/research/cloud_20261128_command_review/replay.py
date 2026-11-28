"""Rebuild centroid evidence from raw radar and the original detector checkpoints."""
import hashlib

import numpy as np
import torch

from review import HOST, IDS, RAW, ROOT, TRAINED, clock, jedan, previous, read, sha, write
from config import REG_TEST_CASES


def main():
    start = clock()
    freeze = read(ROOT / 'freeze.json')
    pins = read(previous.PROJECT / 'results/cloud_20261128_registration_transport/AUDIT.json')['members']
    assert sha(RAW) == freeze['inputs']['raw'] and sha(IDS) == freeze['inputs']['ids']
    with np.load(IDS) as manifest:
        ids, people = manifest['ids'], manifest['users']
    raw = np.load(RAW, mmap_mode='r')
    jedan.init()
    # All indices below are sample identifiers or user roles. No true intent is loaded.
    index = {sample: row for row, sample in enumerate(ids)}
    maps = np.concatenate([jedan.maps(raw, ids[i:i+40]).numpy() for i in range(0, len(ids), 40)])
    results = []
    for case in range(2, 6):
        for person in range(1, 7):
            name = f'case{case}_held{person}'
            checkpoint = TRAINED / name / 'best.pt'
            assert sha(checkpoint) == pins[name+'/best.pt']
            with np.load(HOST / name / 'production.npz') as host, np.load(ROOT / (name+'.npz')) as queue:
                np.testing.assert_array_equal(host['known'], REG_TEST_CASES[case]['base'])
                np.testing.assert_array_equal(queue['base'], host['known'])
                np.testing.assert_array_equal(host['test'], ids[people == person])
                data_ids = np.r_[host['calibration'], host['test']]
                assert len(data_ids) == len(set(data_ids))
                model = jedan.Detector()
                model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
                distances, _, _ = jedan.extract(model, maps, np.array([index[s] for s in data_ids]))
                positions = {s: j for j, s in enumerate(data_ids)}
                assigned = [np.where(host['known'] == p)[0].item() for p in queue['pred']]
                selected = distances[[positions[s] for s in queue['ids']]].astype(float)
                np.testing.assert_array_equal(selected, queue['dist'])
                delta = np.array([row[k] - min(val for j, val in enumerate(row) if j != k)
                                  for k, row in zip(assigned, selected)])
                np.testing.assert_array_equal(delta, queue['score'][2])
                ties = [hashlib.sha256(f'20261128/{case}/{person}/{s}'.encode()).digest() for s in queue['ids']]
                order = sorted(range(len(delta)), key=lambda j: (-delta[j], ties[j]))
                np.testing.assert_array_equal(order, queue['order'][3])
                results.append(dict(case=case, person=person, issued=len(delta)))
    write(ROOT / 'REPLAY.json', dict(raw_sha256=sha(RAW), distinct_clips=len(ids), cells=results,
          issued_decisions=sum(r['issued'] for r in results), exact_distances_scores_orders=True,
          held_intents_loaded=False, wall_cpu=(clock()-start).tolist()))


if __name__ == '__main__':
    main()
