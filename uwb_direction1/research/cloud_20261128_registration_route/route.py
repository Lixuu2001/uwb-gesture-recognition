"""Frozen-base registration and paired native prototype controls."""
from pathlib import Path
import sys
import json
import math
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'cloud_20261128_full_source_inspector'))
from experiment import PROJECT, RAW, IDS, config, dataset, MultiViewOSRNet, extract, sha, clock, write
from uwb_osr.registration import _balanced_shots, _ncm_proto, proto_dist_matrix, conformal_q_vector

ROOT = Path('/workspace/uwb-registration-route')
BASE = np.array([1, 4, 5, 7, 8, 11])
NEW = np.array([[0, 2, 3], [6, 9, 10]])
HOST = Path('/workspace/uwb-inspector-full-source')
DET = Path('/workspace/uwb-jedan-transfer')
ARMS = ('base_only', 'joint', 'base_first', 'new_first', 'prototype_base_first')


def read(path):
    return json.loads(path.read_text())


def bound(path, key, result_dir):
    receipt = PROJECT / 'results' / result_dir / 'PRIVATE_READBACK.json'
    assert sha(path) == read(receipt)['members'][key]


def model_for(h):
    cfg = config()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model = MultiViewOSRNet(cfg, len(BASE))
    path = HOST / f'host{h}.pt'
    bound(path, path.name, 'cloud_20261128_full_source_inspector')
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['model'])
    return cfg, model.eval()


def select(h):
    with np.load(IDS) as f:
        ids, people = f['ids'], f['users']
        assert len(set(ids)) == len(ids) and set(people) == set(range(1, 7))
        src = np.flatnonzero(~np.isin(people, [h, h % 6 + 1]))
        val = np.flatnonzero(people == h % 6 + 1)
        ys, yv = f['labels'][src], f['labels'][val]
        train = src[np.isin(ys, BASE)]
        cal = val[np.isin(yv, BASE)]
        support = []
        for c in NEW.ravel():
            rows = src[ys == c]
            shots = _balanced_shots(rows, people[rows], 5, np.random.RandomState(20261128 + 100*h + c))
            assert len(set(shots)) == 5
            support.append(ids[shots])
        return (ids[train], ys[np.isin(ys, BASE)], ids[cal], yv[np.isin(yv, BASE)],
                ids[people == h], np.array(support))


def nearest(dist, classes, q):
    col = dist.argmin(1)
    return np.where(dist[np.arange(len(col)), col] <= q, classes[col], -1)


def route(base, reg, distances, q):
    novel = nearest(distances[:, 6:], reg, q)
    old = nearest(distances[:, :6], BASE, q)
    return np.column_stack([base, nearest(distances, np.r_[BASE,reg], q),
                            np.where(base >= 0, base, novel), np.where(novel >= 0, novel, base),
                            np.where(old >= 0, old, novel)])


def pilot():
    ROOT.mkdir(exist_ok=True)
    inputs = read(DET / 'input.json')
    for path, key in [(IDS, 'ids'), (RAW, 'raw')]:
        assert sha(path) == inputs[key]
    cfg, model = model_for(1)
    train = select(1)[0]
    raw = np.load(RAW, mmap_mode='r')
    start = clock()
    features = extract(model, dataset(raw, train[:128]), cfg, 'cpu')[0]
    t = clock()-start
    assert torch.isfinite(features).all()
    batches = sum(math.ceil((len(tr)+len(ca)+len(te)+30)/128) for tr,_,ca,_,te,_ in map(select,range(1,7)))
    write(ROOT/'pilot.json', dict(batch_128=t.tolist(), batches=batches, projected=(t*batches).tolist(),
                                   input_sha={k:inputs[k] for k in ('ids','raw')}))
    assert max(t)*batches < 1100


def fold(h):
    start = clock()
    train, yt, cal, yc, test, shots = select(h)
    cfg, model = model_for(h)
    path = DET / f'held{h}/production.npz'
    bound(path, f'held{h}/production.npz', 'cloud_20261128_jedan_transfer')
    with np.load(path) as f:
        for key, value in [('train',train),('validation',cal),('test',test)]:
            np.testing.assert_array_equal(value, f[key])
        base = np.where(f['scores'][:,3]>=f['cuts'][3], f['pred'], -1)
    all_ids = np.r_[train,shots.ravel(),cal,test]
    assert len(set(all_ids)) == len(all_ids)
    raw = np.load(RAW, mmap_mode='r')
    feat = extract(model, dataset(raw, all_ids), cfg, 'cpu')[0]
    fit_count = len(train) + shots.size
    yfit = np.r_[yt, np.repeat(NEW.ravel(),5)]
    bank = {}
    for c in np.r_[BASE, NEW.ravel()]:
        for v in range(3):
            bank[c,v] = (None, *_ncm_proto(feat[:fit_count][yfit == c,v], 'cpu'))
    floor = np.mean([bank[c,v][2] for c in BASE for v in range(3)])
    for k, (_, center, sigma) in bank.items():
        bank[k] = (None,center,floor if sigma < .001 else sigma)
    order = np.r_[BASE, NEW.ravel()]
    centers = np.stack([[bank[c,v][1].numpy() for v in range(3)] for c in order])
    spreads = np.array([[bank[c,v][2] for v in range(3)] for c in order])
    qry = feat[fit_count:]
    d = proto_dist_matrix(bank, order, qry, 3, 'cpu')
    independent = np.column_stack([np.linalg.norm(qry.numpy()-p, axis=2).mean(1)/(s.mean()+1e-6)
                                   for p,s in zip(centers,spreads)])
    np.testing.assert_allclose(d,independent,rtol=2e-5,atol=2e-5)
    rd = dict(n_base=6,n_reg=3,R_cal=d[:len(cal),:6],y_cal=np.searchsorted(BASE,yc))
    q = conformal_q_vector(rd,.05,'global')[0]
    own = np.sort(independent[np.arange(len(cal)),rd['y_cal']])
    qr = own[min(len(cal),math.ceil(.95*(len(cal)+1)))-1]
    np.testing.assert_allclose(q, qr, rtol=2e-5)
    decisions = []
    for i,new in enumerate(NEW):
        cols = np.r_[0:6,6+i*3:9+i*3]
        out = route(base, new, d[len(cal):,cols], q)
        np.testing.assert_array_equal(out,route(base,new,independent[len(cal):,cols],qr))
        decisions.append(out)
    assert np.isfinite(d).all()
    np.savez_compressed(ROOT/f'held{h}.npz',train=train,validation=cal,test=test,support=shots,
                        centers=centers,spreads=spreads,q=q,dist=d[len(cal):],cal_dist=d[:len(cal),:6],
                        base=base,decisions=decisions)
    write(ROOT/f'time{h}.json',dict(wall_cpu=(clock()-start).tolist(),train=len(train),
                                    support=shots.size,validation=len(cal),test=len(test)))


if __name__ == '__main__':
    if sys.argv[1]=='pilot':
        pilot()
    else:
        fold(int(sys.argv[1]))
