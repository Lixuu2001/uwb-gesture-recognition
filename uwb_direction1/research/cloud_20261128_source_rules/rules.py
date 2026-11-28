"""Estimate the transfer of 22 class-associated conjunctions after excluding a person."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT/'tools'))
from second_order_core import fit_family, score
sys.path.insert(0, str(PROJECT/'research/cloud_20261128_event_retrieval'))
from screen import CELLS, clock, sha, write

ROOT = Path('/workspace/uwb-source-rules')
BANK = Path('/workspace/uwb-projected-echo/production/features.npz')
PAIRS = np.array(list(combinations(range(63), 2)))
ARMS = ('robust', 'pooled', 'singles')


def load_inputs(pilot):
    reference = json.loads((PROJECT/'results/cloud_20261128_projected_echo/AUDIT.json').read_text())
    assert sha(BANK) == reference['hashes']['features.npz']
    assert sha(CELLS) == '1be498eecee8adc41a5fb60db64a01da1902c2771727c342d29da1ae894e2624'
    with np.load(CELLS) as z:
        ids, users, labels = (z[k] for k in ('ids', 'people', 'labels'))
    classes = np.unique(labels)
    assert len(classes)==11 and set(users)=={3,4,5,6} and len(np.unique(ids))==880
    cells = [np.flatnonzero((users==p)&(labels==g)) for p in range(3,7) for g in classes]
    assert all(len(cell)==20 for cell in cells)
    ix = np.concatenate([cell[:8] if pilot else cell for cell in cells])
    with np.load(BANK) as z:
        bank_ids=z['ids']
        rows=np.searchsorted(bank_ids,ids[ix])
        np.testing.assert_array_equal(bank_ids[rows],ids[ix])
        grid=z['grid'][rows]
    return ids[ix], users[ix], labels[ix], grid.reshape(len(ix),3,3,3,7).sum(axis=3).reshape(len(ix),63)


def select_rules(rules, y, people):
    groups=np.unique(people)
    classes=np.unique(y)
    hits=np.array([[rules[(people==p)&(y==g)].sum(0) for g in classes] for p in groups])
    n=np.array([[( (people==p)&(y==g) ).sum() for g in classes] for p in groups])
    assert (n==n.flat[0]).all()
    # Equal-sized cells give each class and each person equal weight.
    support=hits.sum(1)/n.sum(1)[:,None]
    contrast=len(classes)*hits-hits.sum(axis=1,keepdims=True)
    cols=np.arange(len(PAIRS))
    found={}
    for name,rank,s in [('robust',contrast.min(0),support),('pooled',contrast.sum(0),support.mean(0,keepdims=True))]:
        keep=cols[((s>=.05)&(s<=.95)).all(0)]
        if len(keep)<2:
            raise ValueError('Insufficient eligible rule pairs')
        found[name]=np.stack([keep[np.lexsort((keep,-row[keep]))[:2]] for row in rank])
    return found, hits, n


def design(literals, pairs, idx):
    return np.column_stack((literals, pairs[:,idx.ravel()])) if idx is not None else literals


def run(phase):
    dest=ROOT/phase
    dest.mkdir(parents=True,exist_ok=False)
    start=clock()
    ids,u,y,x=load_inputs(phase=='pilot')
    costs=[]
    for p in range(3,7):
        tr,te=u!=p,u==p
        threshold=np.median(x[tr],axis=0)
        literal=x>threshold
        conjunction=literal[:,PAIRS[:,0]] & literal[:,PAIRS[:,1]]
        selected,hits,n=select_rules(conjunction[tr],y[tr],u[tr])
        state=dict(train=ids[tr],test=ids[te],threshold=threshold,classes=np.unique(y[tr]),
                   training_hits=hits,training_counts=n,**selected)
        t=clock()
        for arm in ARMS:
            cols=selected.get(arm)
            a=design(literal[tr],conjunction[tr],cols)
            mean,sd,bias,coef=fit_family(a,y[tr],u[tr],[.1])
            for k,v in zip(('mean','sd','bias','coef'),(mean,sd,bias,coef[0])):
                state[arm+'_'+k]=v
        fit=clock()-t
        t=clock()
        for arm in ARMS:
            a=design(literal[te],conjunction[te],selected.get(arm))
            state[arm+'_scores']=score(a,*(state[arm+'_'+k] for k in ('mean','sd','bias','coef')))
        costs.append(dict(fit=fit.tolist(),predict=(clock()-t).tolist()))
        if phase!='pilot':
            np.savez_compressed(dest/f'fold{p}.npz',**state)
    if phase!='pilot':
        np.savez_compressed(dest/'inputs.npz',ids=ids,people=u,labels=y,energy=x,pairs=PAIRS)
    total=clock()-start
    write(dest/'cost.json',dict(total=total.tolist(),folds=costs))
    if phase=='pilot':
        projected=8*total+20
        write(ROOT/'admission.json',dict(projection=projected.tolist(),ceiling=300))
        assert max(projected)<=300


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=('pilot','production','replay'))
    run(parser.parse_args().phase)
