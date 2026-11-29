"""Integrity scores for a received triple, without access to its intended donor."""
import hashlib
import numpy as np

EPS = 1e-12
PAIRS = ((0, 1), (0, 2), (1, 2))
ARMS = ('activity','semantic','combined','timing','reversal')
COLS = ([0,1,2,3,4,5], list(range(6,12)), list(range(12)), list(range(15)), [*range(12),15,16,17])


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), EPS)


def descriptors(raw):
    power = np.square(raw, dtype=np.float64)
    frame = power.mean(axis=-1)
    energy = np.log(np.maximum(frame.mean(axis=-1), EPS))
    timing = frame.reshape(-1,3,18,5).mean(axis=-1)
    timing = unit(timing-timing.mean(axis=-1,keepdims=True))
    block = power.reshape(-1,3,9,10,9,21).mean(axis=(3,5))
    semantic = unit(np.sqrt(block).reshape(-1,3,81))
    return energy,timing,semantic


def digest(key,i):
    return hashlib.sha256(f'trial-pair-v1/{key}/{i}'.encode()).digest()


def donor_indices(ids,people):
    donor=np.empty(len(ids),int)
    for p in np.unique(people):
        rows=sorted(np.flatnonzero(people==p),key=lambda j:digest('donor',ids[j]))
        donor[rows]=np.roll(rows,-1)
    view=np.array([int.from_bytes(digest('view',i),'big')%3 for i in ids])
    assert np.all(donor!=np.arange(len(ids))) and np.array_equal(np.sort(donor),np.arange(len(ids)))
    return donor,view


def agreement(energy,timing,semantic,templates):
    scores=np.einsum('nvd,cvd->nvc',semantic,templates)
    predicted=scores.argmax(-1)
    centered=unit(scores-scores.mean(axis=-1,keepdims=True))
    activity=[]; labels=[]; aligned=[]; reversed_time=[]
    for i,j in PAIRS:
        d=energy[:,i]-energy[:,j]
        activity.extend((d,np.abs(d)))
        labels.extend(((centered[:,i]*centered[:,j]).sum(1),predicted[:,i]!=predicted[:,j]))
        aligned.append((timing[:,i]*timing[:,j]).sum(1))
        reversed_time.append((timing[:,i]*timing[:,j,::-1]).sum(1))
    return np.column_stack(activity+labels+aligned+reversed_time)


def paired(desc,templates,donor,view):
    rows=np.arange(len(donor))
    clean=agreement(*desc,templates)
    swapped=[x.copy() for x in desc]
    for y,x in zip(swapped,desc):
        y[rows,view]=x[donor,view]
    return np.stack([clean,agreement(*swapped,templates)])


def flag(scores,cuts):
    online=scores>cuts[:,None,None]
    budget=online[3].sum()
    # Deterministic ties resolved by interleaved sample order.
    ranked=np.zeros_like(online)
    for i,s in enumerate(scores):
        order=np.argsort(-s.T.ravel(),kind='stable')[:budget]
        ranked[i,order%2,order//2]=True
    return online,ranked
