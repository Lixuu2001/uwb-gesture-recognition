"""Add a specific old-gesture name to a generic enrollment warning."""
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'cloud_20261128_collision_forecast'))
from forecast import (HOST, MAP, IDS, RAW, ROOT as FORECAST, TRAINED, previous, jedan, split,
                      read, write, sha, clock)
from feedback import summarize

ROOT = Path('/workspace/uwb-conflict-naming')
ARMS = ('plurality','balanced_hard','stable_hard','balanced_soft','stable_soft','silent')


def leader(values):
    tops = np.flatnonzero(values == values.max())
    return int(tops[0]) if len(tops) == 1 else -1


def name_group(logits, accepted, owners, base):
    result = np.full(len(ARMS),-1,dtype=int)
    if accepted.sum() < 3:
        return result
    x = logits[accepted].astype(np.float64)
    people = owners[accepted]
    votes = np.eye(len(base))[x.argmax(1)]
    weights = np.exp(x-x.max(axis=1,keepdims=True))
    probs = weights/weights.sum(axis=1,keepdims=True)
    mode = leader(votes.sum(0))
    if mode >= 0:
        result[0] = base[mode]
    for values, index in [(votes,1),(probs,3)]:
        by_person = np.asarray([values[people==u].mean(0) for u in np.unique(people)])
        top = leader(by_person.mean(0))
        if top < 0:
            continue
        result[index] = base[top]
        if len(by_person)>=2 and all(leader(np.delete(by_person,i,axis=0).mean(0))==top
                                     for i in range(len(by_person))):
            result[index+1] = base[top]
    return result


def cell(c,h):
    start = clock()
    cellname = f'case{c}_held{h}'
    ids,base,novel,_,_,_,shots,_,_ = split(c,h)
    path = FORECAST/cellname/'forecast.npz'
    pins = read(previous.PROJECT/'results/cloud_20261128_collision_forecast/AUDIT.json')['members']
    assert sha(path)==pins[cellname+'/forecast.npz']
    with np.load(path) as f:
        np.testing.assert_array_equal(f['support'],ids[shots])
        np.testing.assert_array_equal(f['novel'],novel.ravel())
        owners,accepted = f['source'][f['owners']],f['margin']>=0
    with np.load(IDS) as f:
        np.testing.assert_array_equal(owners,f['users'][shots])
    assert set(owners.ravel()).isdisjoint([h,h%6+1])
    host = HOST/cellname/'host.pt'
    previous.bound(host,cellname+'/host.pt','cloud_20261128_inspector_transport')
    cfg = previous.config()
    model = previous.MultiViewOSRNet(cfg,len(base))
    model.load_state_dict(torch.load(host,weights_only=True,map_location='cpu')['model'])
    ds = previous.dataset(np.load(RAW,mmap_mode='r'),ids[shots.ravel()])
    _,logits,_ = previous.extract(model,ds,cfg,'cpu')
    model.eval()
    with torch.no_grad():
        single = np.vstack([model(x.unsqueeze(0))['logits'].numpy() for x,_ in ds])
    np.testing.assert_allclose(logits,single,rtol=2e-5,atol=1e-5)
    def decide(matrix):
        rows = matrix.reshape(6,5,6)
        return np.stack([name_group(x,a,u,base) for x,a,u in zip(rows,accepted,owners)])
    names = decide(logits)
    np.testing.assert_array_equal(names,decide(single))
    for i,x in enumerate(logits.reshape(6,5,6)):
        ids_out = np.where(accepted[i],base[x.argmax(1)],-1)
        raw = summarize(ids_out,owners[i])['most_frequent_base']
        expect = raw if raw is not None and accepted[i].sum()>=3 else -1
        assert names[i,0]==expect
    with (ROOT/(cellname+'.npz')).open('xb') as stream:
        np.savez_compressed(stream,base=base,novel=novel.ravel(),support=ids[shots],owners=owners,
                            accepted=accepted,logits=logits.reshape(6,5,6),names=names)
    return dict(case=c,held=h,wall_cpu=(clock()-start).tolist(),host_sha=sha(host),forecast_sha=sha(path))


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    (ROOT/'campaign.lock').touch(exist_ok=False)
    t = clock()
    jedan.init()
    inputs=read(previous.PROJECT/'results/cloud_20261128_registration_transport/PILOT.json')['inputs']
    for path,key in [(IDS,'ids'),(RAW,'raw')]:
        assert sha(path)==inputs[key]
    costs=[cell(2,1)]
    write(ROOT/'pilot.json',costs[0])
    assert costs[0]['wall_cpu'][1]*24 < 300
    for c in range(2,6):
        for h in range(1,7):
            if (c,h)!=(2,1):
                costs.append(cell(c,h))
            assert (clock()-t)[0] < 600 and (clock()-t)[1] < 300
    write(ROOT/'costs.json',dict(cells=costs,wall_cpu=(clock()-t).tolist(),inputs=inputs))
