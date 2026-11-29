"""Batch review under a fixed annotation budget."""
import hashlib
import numpy as np
from scipy.stats import rankdata

BUDGET=8
ARMS=('view_weighted','view_unweighted','pooled_weighted','farthest','novelty','uniform','filtered')


def kernels(features):
    a=features.transpose(1,0,2).astype(float)
    a/=np.maximum(np.linalg.norm(a,axis=2,keepdims=True),1e-12)
    d=np.clip(1-a@a.swapaxes(1,2),0,2)
    upper=np.triu_indices(d.shape[1],1)
    bw=[]
    for v in d:
        np.fill_diagonal(v,0.)
        z=v[upper];bw.append(np.median(z[z>0]) if np.any(z>0) else 1.)
    return d,np.exp(-d/np.asarray(bw)[:,None,None]),np.array(bw)


def cover(sim,weights):
    n=len(weights)
    covered=np.zeros(sim.shape[:2])
    chosen=[]
    for _ in range(BUDGET):
        gain=(np.maximum(sim-covered[:,:,None],0.).sum(0)*weights[:,None]).sum(0)
        gain[chosen]=-np.inf
        i=int(np.argmax(gain))
        covered=np.maximum(covered,sim[:,:,i])
        chosen.append(i)
    return chosen


def select(features,ids,novelty,case,held):
    assert len(ids)>=2*BUDGET and np.all(np.diff(ids)>0)
    assert np.isfinite(features).all() and np.isfinite(novelty).all()
    d,sim,bw=kernels(features)
    weights=rankdata(novelty)/len(ids)
    high=np.lexsort((ids,-novelty))
    pool=sim.mean(0,keepdims=True)
    selected=[cover(sim,weights),cover(sim,np.ones(len(ids))),cover(pool,weights)]
    dist=d.mean(0); ff=[high[0]]
    for _ in range(BUDGET-1):
        gap=dist[ff].min(0);gap[ff]=-np.inf;ff.append(int(gap.argmax()))
    uniform=sorted(range(len(ids)),key=lambda i:hashlib.sha256(f'discovery-v1/{case}/{held}/{ids[i]}'.encode()).digest())
    subset=np.sort(high[:(len(ids)+1)//2])
    filtered=subset[cover(pool[:,subset][:,:,subset],np.ones(len(subset)))]
    selected.extend([ff,high[:BUDGET],uniform[:BUDGET],filtered])
    assert all(len(set(row))==BUDGET for row in selected)
    return ids[np.asarray(selected)],bw,weights
