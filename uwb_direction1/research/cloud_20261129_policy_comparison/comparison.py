"""Sample and compare two dispatchers on a frozen finite queue."""
from functools import lru_cache
import numpy as np
from scipy.stats import hypergeom

ARMS = ('all', 'changed', 'ambiguous', 'proportional')


def strata(arm, ids, changed, gap):
    idx = np.flatnonzero(changed)
    if not len(idx):
        return []
    if arm == 'all':
        return [(np.arange(len(ids)), min(24,len(ids)))]
    if arm == 'changed':
        return [(idx, min(24,len(idx)))]
    if arm not in ARMS[2:]:
        raise ValueError('Unknown audit design')
    order = idx[np.lexsort((ids[idx],gap[idx]))]
    split = (len(idx)+2)//3
    groups = [order[:split],order[split:]]
    budget = min(len(idx),24)
    if not len(groups[1]):
        return [(groups[0],budget)]
    n = budget//2 if arm=='ambiguous' else int(np.floor(budget*split/len(idx)+.5))
    n = min(max(n,1,budget-len(groups[1])),split,budget-1)
    return [(groups[0],n),(groups[1],budget-n)]


@lru_cache(maxsize=256)
def count_limits(N,n,S):
    """For each observed count, lower/upper totals accepted by both exact tails."""
    k=np.arange(n+1)
    if n==N:
        return np.stack([k,k])
    alpha=.05/(4*S)
    # First feasible K such that P_K(X >= k) >= alpha. Reflect for upper bound.
    lo=k.copy()
    hi=N-n+k
    while np.any(lo<hi):
        mid=(lo+hi)//2
        supported=hypergeom.sf(k-1,N,mid,n)>=alpha
        lo=np.where(supported,lo,mid+1)
        hi=np.where(supported,mid,hi)
    return np.stack([lo,N-lo[::-1]])


def compare(N, changes, sizes, reviewed):
    """One or several audits: reviewed[s] contains only adjudicated paired gains."""
    if N<1 or not 0<=changes<=N or sum(sizes)>N or len(sizes)!=len(reviewed):
        raise ValueError('Invalid finite queue or stratum sizes')
    if not changes and not sizes:
        return 0.,0.,0.
    if not sizes:
        raise ValueError('Changed actions require reviews')
    estimate=lower=upper=0.
    for size,gains in zip(sizes,reviewed):
        gains=np.asarray(gains)
        n=gains.shape[-1]
        if not 1<=n<=size or not np.isin(gains,[-1,0,1]).all():
            raise ValueError('Invalid sample of paired loss differences')
        pos=(gains==1).sum(axis=-1)
        neg=(gains==-1).sum(axis=-1)
        low,high=count_limits(size,n,len(sizes))
        estimate=estimate+size*(pos-neg)/n
        lower=lower+low[pos]-high[neg]
        upper=upper+high[pos]-low[neg]
    return estimate/N,np.maximum(lower,-changes)/N,np.minimum(upper,changes)/N
