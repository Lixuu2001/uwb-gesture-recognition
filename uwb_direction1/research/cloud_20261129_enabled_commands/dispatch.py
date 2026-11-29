"""Gate disabled native proposals using an externally supplied command menu."""
from itertools import combinations
import numpy as np

ARMS=('suppress','host','nearest','gap','radius')


def menus(classes):
    return list(combinations(sorted(int(k) for k in classes if k!=11),2))


def candidates(classes, enabled, distance):
    mask=np.isin(classes,enabled)
    if len(set(enabled))!=2 or 11 in enabled or mask.sum()!=2 or mask.all():
        raise ValueError('Expected two enabled active classes and at least one forbidden class')
    if distance.ndim!=2 or distance.shape[1]!=len(classes) or not np.isfinite(distance).all():
        raise ValueError('Expected finite native distances for every class')
    target=np.where(mask,distance,np.inf).argmin(axis=1)
    own=distance[np.arange(len(target)),target]
    gap=np.where(mask,np.inf,distance).min(axis=1)-own
    return mask,target,own,gap


def calibrate(classes, labels, active, issued, distance):
    y=labels[active]
    radius=np.full(len(classes),-np.inf)
    for i,c in enumerate(classes):
        values=distance[y==c,i]
        if values.size:
            radius[i]=np.quantile(values,.90,method='higher')
    disabled_count=0
    scores=[[],[]]
    known=np.isin(labels,classes)&(labels!=11)
    for menu in menus(classes):
        _,t,own,gap=candidates(classes,menu,distance)
        disabled=known&~np.isin(labels,menu)
        disabled_count+=int(disabled.sum())
        eligible=disabled[active]&~np.isin(issued,menu)&(gap>0)
        scores[0].extend(gap[eligible])
        scores[1].extend(gap[eligible&(own<=radius[t])])
    budget=disabled_count//100
    cuts=[np.inf if not disabled_count else (sorted(v,reverse=True)[budget] if len(v)>budget else 0.) for v in scores]
    return radius,np.asarray(cuts),disabled_count


def dispatch(classes, menu, native, distance, logits, radius, cuts):
    """Return all control policies and the candidate, one column per native event.

    distance and logits contain rows for native active events in the same order.
    """
    native=np.asarray(native)
    active=(native>=0)&(native!=11)
    mask,t,own,gap=candidates(classes,menu,distance)
    if distance.shape!=logits.shape or len(t)!=int(active.sum()) or not np.isfinite(logits).all():
        raise ValueError('Input scores must align with native active events')
    keep=np.isin(native,menu)
    blocked=~keep[active]
    result=np.tile(np.where(keep,native,-1),(len(ARMS),1))
    rows=np.flatnonzero(active)[blocked]
    h=np.where(mask,logits,-np.inf).argmax(axis=1)
    result[1,rows]=classes[h[blocked]]
    result[2,rows]=classes[t[blocked]]
    for arm,accept in [(3,gap>cuts[0]),(4,(gap>cuts[1])&(own<=radius[t]))]:
        decided=blocked&accept
        result[arm,np.flatnonzero(active)[decided]]=classes[t[decided]]
    return result
