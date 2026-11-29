"""Apply a source-calibrated uniform contraction before native prototype routing."""
import numpy as np

ARMS = ("ordinary","center","radius","both","fixed_name","source_scale")


def scale_bank(spreads, factor):
    if not np.isfinite(factor) or not 0 < factor <= 1:
        raise ValueError("expected a positive contraction factor at most one")
    return np.asarray(spreads) * factor


def numerators(query, centers):
    return np.column_stack([np.linalg.norm(query-p,axis=-1).mean(axis=1) for p in centers])


def decisions(query,native,classes,centers,spreads,scale,q):
    """centers/spreads contain the ordinary and previously trimmed banks, in that order."""
    original, trimmed = (numerators(query,c) for c in centers)
    r0,r1 = (r.mean(axis=-1)+1e-6 for r in spreads)
    scaled = scale_bank(spreads[0],scale).mean(axis=-1)+1e-6
    distances = (original/r0,trimmed/r0,original/r1,trimmed/r1,original/r1,original/scaled)
    names = np.stack([d.argmin(1) for d in distances])
    names[4] = names[0]
    rows = np.arange(len(query))
    actions = [np.where(native>=0,native,np.where(d[rows,k]<=q,classes[k],-1))
               for d,k in zip(distances,names)]
    return np.array(actions,dtype=np.int8),classes[names].astype(np.int8)
