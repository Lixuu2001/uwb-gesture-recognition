"""Independently reconstruct every gallery and cosine, then release the source screen."""
from pathlib import Path
import argparse
import json

import numpy as np

from screen import ROOT, RAW, ARMS, sha, write


def audit():
    prod = ROOT/'production'
    hashes = {name: sha(prod/name) for name in ('features.npz', 'models.npz', 'retrieval.npz')}
    assert all(sha(ROOT/'replay'/name) == value for name, value in hashes.items())
    with np.load(prod/'features.npz') as bank, np.load(prod/'models.npz') as models, np.load(prod/'retrieval.npz') as examples:
        ids, people, labels = (bank[k] for k in ('ids','people','labels'))
        power = np.load(RAW, mmap_mode='r')[ids[0],0].astype(float)**2
        features, nuisance, profiles = (bank[k] for k in ('features','nuisance','profiles'))
        ref = [np.log1p(power[t:t+10, j:j+27].mean()/power.mean()) for t in range(0,90,10) for j in range(0,189,27)]
        np.testing.assert_allclose(features[0,0], ref)
        checked = 0
        for key in examples.files:
            if not key.endswith('_ids'):
                continue
            p, g, views, _ = key.split('_')
            a, b = map(int, views)
            ix = np.flatnonzero((people == int(p)) & (labels == int(g)))
            np.testing.assert_array_equal(models[f'train{p}'], ids[people != int(p)])
            observed = examples[key]
            np.testing.assert_array_equal(observed[:,0], ids[ix])
            nu = nuisance[ix,b]
            sd = nu.std(0)
            sd[sd == 0] = 1
            gallery = []
            for j, idx in enumerate(ids[ix]):
                near = sorted((k for k in range(len(ix)) if k != j), key=lambda k:(abs(idx-ids[ix[k]]),ids[ix[k]]))[:8]
                hard = sorted(near, key=lambda k:(np.linalg.norm((nu[k]-nu[j])/sd),ids[ix[k]]))[:3]
                gallery.append([j,*hard])
            gallery = np.array(gallery)
            np.testing.assert_array_equal(observed, ids[ix[gallery]])
            tag = key[:-4]
            saved = examples[tag+'_scores']
            for arm, control in enumerate(ARMS):
                vectors = []
                for v in (a,b):
                    if control == 'activity':
                        z = profiles[ix,v]
                    else:
                        prefix = f'{p}_{min(a,b)}{max(a,b)}_{control}_{int(v==max(a,b))}_'
                        z = ((features[ix,v] - models[prefix+'mean'])/models[prefix+'scale']) @ models[prefix+'weights']
                    norms = np.linalg.norm(z,axis=1)
                    vectors.append(z/np.where(norms==0,1,norms)[:,None])
                matrix = vectors[0] @ vectors[1].T
                np.testing.assert_allclose(saved[arm],np.take_along_axis(matrix,gallery,axis=1),rtol=1e-10,atol=2e-12)
            checked += len(ix)
    assert checked == 4800
    write(ROOT/'audit.json', dict(hashes=hashes, queries=checked, directions=6, independent_score_entries=checked*4*3))


def summarize():
    proof=json.loads((ROOT/'PRIVATE_READBACK.json').read_text())
    assert all(proof[k] for k in ('verified','owner_only','raw_readback_verified'))
    assert proof['audit_sha256']==sha(ROOT/'audit.json')
    for k,h in json.loads((ROOT/'audit.json').read_text())['hashes'].items():
        assert sha(ROOT/'production'/k)==h
    (ROOT/'release.lock').touch(exist_ok=False)
    cells=[]
    with np.load(ROOT/'production/retrieval.npz') as z:
        for k in z.files:
            if k.endswith('_scores'):
                p,g,v,_=k.split('_')
                s=z[k]
                best=s==s.max(axis=2,keepdims=True)
                cells.append(dict(person=int(p),gesture=int(g),views=v,
                                  top1=(best[:,:,0]/best.sum(axis=2)).mean(axis=1).tolist(),
                                  mean_nuisance_distance=z[k[:-7]+'_distances'].mean(axis=0).tolist()))
    means=np.stack([np.mean([s['top1'] for s in cells if s['person']==p],axis=0) for p in range(3,7)])
    avg=means.mean(axis=0)
    delta=means[:,0,None]-means[:,1:]
    passed=avg[0]>=.4 and np.all(delta.mean(axis=0)>=.05) and np.all((delta>1e-10).sum(axis=0)>=3)
    write(ROOT/'SOURCE_CHECK.json',dict(arms=ARMS,persons=means.tolist(),mean=avg.tolist(),passed=bool(passed),
                                      average_nuisance_distance=np.mean([c['mean_nuisance_distance'] for c in cells],axis=0).tolist(),cells=cells))
    print(avg,means,bool(passed))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('audit','summarize'))
    args=parser.parse_args()
    (audit if args.action=='audit' else summarize)()
