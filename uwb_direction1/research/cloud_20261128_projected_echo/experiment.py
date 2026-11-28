"""Finite directional quantiles for each radar's time–range energy map."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT/'tools'))
from second_order_core import fit_family, score

sys.path.insert(0, str(PROJECT/'research/cloud_20261128_event_retrieval'))
from screen import RAW, clock, sha, write

IDS = Path('/workspace/uwb-motif-private/production/source_ids.npz')
CACHE = Path('/workspace/uwb-bit-private/production')
ROOT = Path('/workspace/uwb-projected-echo')
ANGLES = ((1,0),(0,1),(1,1),(1,-1),(1,2),(1,-2),(2,1),(2,-1))
HEADS = ('joint','product','grid','axes','gap','standalone')
CONTROLS = ('product','grid','axes','gap','native')
LEVELS = np.arange(1,10)/10


def quantiles(mass):
    t, r = np.indices((9,7))
    flat = mass.reshape(*mass.shape[:2],63)
    blocks = []
    for a,b in ANGLES:
        coord = (3*a*(t-4) + 4*b*(r-3)).ravel()
        values, inverse = np.unique(coord, return_inverse=True)
        bins = flat @ np.eye(len(values))[inverse]
        cdf = np.cumsum(bins, axis=-1)
        cdf /= cdf[..., -1:]
        positions = np.stack([(cdf < q).sum(axis=-1) for q in LEVELS], axis=-1)
        blocks.append(values[positions]/(12*np.hypot(a,b)))
    return np.stack(blocks, axis=2)


def extract(raw, ids):
    chunks = {k:[] for k in ('grid','joint','product')}
    for block in np.array_split(ids, (len(ids)+31)//32):
        x = np.square(raw[block], dtype=float)
        mass = x.reshape(len(block),3,9,10,7,27).mean(axis=(3,5))
        total = mass.sum(axis=(2,3), keepdims=True)
        mass = np.divide(mass, total, out=np.full_like(mass,1/63), where=total>0)
        prod = mass.sum(axis=2, keepdims=True)*mass.sum(axis=3, keepdims=True)
        chunks['grid'].append(mass)
        chunks['joint'].append(quantiles(mass))
        chunks['product'].append(quantiles(prod))
    return {k:np.concatenate(v) for k,v in chunks.items()}


def design(arm, bank, rows, gap):
    if arm == 'gap':
        return gap
    key = 'joint' if arm in ('axes','standalone') else arm
    part = bank[key][rows]
    if arm == 'axes':
        part = part[:,:,:2]
    part = part.reshape(len(rows), -1)
    return part if arm=='standalone' else np.column_stack((gap,part))


def run(phase):
    start = clock()
    dest = ROOT/phase
    dest.mkdir(parents=True, exist_ok=False)
    assert sha(RAW)=='3004e7a2aa44cb4ffd763a6ef3bf30c85d2b7dc0499140c195c48fa3ed6ce519'
    assert sha(IDS)=='d932f8910326ebf9c114c36e90026e5bf1cf8fdc71233816c9b389dabe3bdc50'
    refs=json.loads((PROJECT/'results/cloud_20261128_bit_error_dependence/BLIND_AUDIT.json').read_text())
    pilot = phase=='pilot'
    costs=[]
    with np.load(IDS) as z:
        ids, users = z['ids'], z['users']
        assert len(np.unique(ids))==6900 and set(users)==set(range(1,7))
        sub = np.arange(len(ids))
        if pilot:
            source = sub[users>=3]
            labels = z['labels'][source]
            cells = [source[(users[source]==p)&(labels==g)] for p in range(3,7) for g in range(12)]
            cells = [c for c in cells if len(c)]
            sub = np.sort(np.concatenate([c[:220//len(cells)+int(k<220%len(cells))] for k,c in enumerate(cells)]))
        t = clock()
        bank = extract(np.load(RAW,mmap_mode='r'),ids[sub])
        extraction = clock()-t
        if not pilot:
            np.savez_compressed(dest/'features.npz',ids=ids,**bank)
        for h in ([1] if pilot else range(1,7)):
            splits = {k:np.flatnonzero(mask) for k,mask in
                      [('train',~np.isin(users,[h,h%6+1])),('test',users==h),('validation',users==h%6+1)]}
            f = CACHE/f'features{h}.npz'
            assert sha(f)==refs[h-1]['hashes']['features']
            with np.load(f) as frozen:
                for k,ix in splits.items():
                    np.testing.assert_array_equal(frozen[k],ids[ix])
                tr, te = splits['train'], splits['test']
                labels = z['labels'][sub if pilot else tr]
                u = users[sub if pilot else tr]
                if pilot:
                    loc = np.searchsorted(tr,sub)
                    np.testing.assert_array_equal(tr[loc],sub)
                    gap_train = gap_test = frozen['train_x'][loc]
                    tr = te = np.arange(len(sub))
                else:
                    gap_train,gap_test = frozen['train_x'],frozen['test_x']
                state, pred = {}, {}
                t = clock()
                for arm in HEADS:
                    mean, scale, bias, coef = fit_family(design(arm,bank,tr,gap_train),labels,u,[.1])
                    for k,val in zip(('mean','scale','bias','coef'),(mean,scale,bias,coef[0])):
                        state[arm+'_'+k] = val
                split = clock()
                for arm in HEADS:
                    pred[arm] = score(design(arm,bank,te,gap_test),
                                      *(state[arm+'_'+k] for k in ('mean','scale','bias','coef')))
                costs.append(dict(fit=(split-t).tolist(),inference=(clock()-split).tolist()))
                if not pilot:
                    np.savez_compressed(dest/f'head{h}.npz',train=ids[tr],validation=ids[splits['validation']],**state)
                    np.savez_compressed(dest/f'blind{h}.npz',test=ids[te],native=frozen['test_logits'],**pred)
    write(dest/'cost.json',dict(extraction=extraction.tolist(),folds=costs,total=(clock()-start).tolist()))
    if pilot:
        head = np.array(costs[0]['fit']) + costs[0]['inference']
        projection = 2*(35*extraction + 150*head)+90
        write(ROOT/'admission.json',dict(projection=projection.tolist(),limit=900))
        assert np.all(projection<=900)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=('pilot','production','replay'))
    run(parser.parse_args().phase)
