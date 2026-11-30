"""Range subspaces and equal-person class templates for fixed temporal segments."""
from pathlib import Path
import hashlib
import json
import time

import numpy as np
from scipy.linalg import eigh

HERE = Path(__file__).resolve().parent
RAW = Path("/workspace/uwb-range-private/X_clutterremoved.npy")
PANEL = Path("/workspace/uwb-duration-private/production/materials.npz")
IDS = Path("/workspace/uwb-motif-private/production/source_ids.npz")
OUT = Path("/workspace/uwb-ordered-subspaces")
ARMS = ("ordered", "whole", "order_free", "reversed", "power")
RAW_SHA = "3004e7a2aa44cb4ffd763a6ef3bf30c85d2b7dc0499140c195c48fa3ed6ce519"
PANEL_SHA = "1be498eecee8adc41a5fb60db64a01da1902c2771727c342d29da1ae894e2624"
IDS_SHA = "d932f8910326ebf9c114c36e90026e5bf1cf8fdc71233816c9b389dabe3bdc50"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def clock():
    return np.array([time.monotonic(),time.process_time()])


def extract(raw, ids):
    bases = np.empty((len(ids),4,3,2,189), dtype="f")
    power = np.empty((len(ids),3,3,189), dtype="f")
    for lo in range(0,len(ids),12):
        sl = slice(lo,lo+12)
        clips = raw[ids[sl]].astype(float)
        for t, frames in enumerate((slice(0,30),slice(30,60),slice(60,90),slice(None))):
            x = clips[:,:,frames,:]
            z = x-x.mean(-2,keepdims=True)
            if t < 3:
                p = (z*z).sum(-2)
                power[sl,t] = p/np.maximum(p.sum(-1,keepdims=True),1e-300)
            eig, left = np.linalg.eigh(z @ z.swapaxes(-1,-2))
            sigma = np.sqrt(np.maximum(eig[...,-2:],0))
            ok = sigma > np.maximum(sigma[...,-1:],1e-150)*1e-9
            b = left[...,-2:].swapaxes(-1,-2) @ z
            bases[sl,t] = np.where(ok[...,None], b/np.where(ok,sigma,1)[...,None], 0)
    return bases, power


def person_cells(bases, power, labels, users):
    cells = {}
    for user in np.unique(users):
        for k in np.unique(labels[users==user]):
            take = (users==user)&(labels==k)
            x = bases[take].astype(float).transpose(1,2,0,3,4).reshape(4,3,-1,189)
            cells[int(user),int(k)] = ((x.swapaxes(-1,-2) @ x)/int(take.sum()),
                                       power[take].mean(0,dtype=float))
    return cells


def templates(cells, source, classes):
    basis, profiles = [], []
    for k in classes:
        group = [cells[u,k] for u in source if (u,k) in cells]
        assert group
        matrix = np.mean([p for p,_ in group],axis=0)
        directions = [eigh(z,subset_by_index=(187,188),check_finite=False)[1].T
                      for z in matrix.reshape(-1,189,189)]
        basis.append(np.reshape(directions,(4,3,2,189)))
        profiles.append(np.sqrt(np.mean([p for _,p in group],axis=0)))
    return np.stack(basis), np.stack(profiles)


def matches(bases, power, basis, profiles):
    # Each matmul computes every query/class canonical-correlation overlap for one view.
    n, c = len(bases), len(basis)
    def compare(t, s):
        value = np.zeros((n,c))
        for v in range(3):
            left = bases[:,t,v].reshape(n*2,189).astype(float)
            right = basis[:,s,v].reshape(c*2,189)
            prod = (left @ right.T).reshape(n,2,c,2)
            value += np.square(prod).sum((1,3))/6
        return value
    pairs = np.stack([[compare(t,s) for s in range(3)] for t in range(3)])
    power_score = np.einsum('ntvr,ktvr->nk',np.sqrt(power).astype(float),profiles,optimize=True)/9
    out = dict(ordered=np.mean([pairs[t,t] for t in range(3)],axis=0),whole=compare(3,3),
               order_free=pairs.mean((0,1)),reversed=np.mean([pairs[t,2-t] for t in range(3)],axis=0),
               power=power_score)
    assert all(np.isfinite(x).all() for x in out.values())
    return out


def source_screen():
    OUT.mkdir(mode=0o700,exist_ok=True)
    assert sha(RAW)==RAW_SHA and sha(PANEL)==PANEL_SHA
    with np.load(PANEL) as f:
        ids,u,y = (f[k] for k in ("ids","people","labels"))
    classes = np.unique(y)
    assert len(set(ids))==880 and set(u)=={3,4,5,6} and len(classes)==11
    assert all(((u==h)&(y==k)).sum()==20 for h in set(u) for k in classes)
    raw = np.load(RAW,mmap_mode="r")
    start = clock()
    basis,power = extract(raw,ids)
    split = clock()
    cells = person_cells(basis,power,y,u)
    stats, payload = [], dict(ids=ids,users=u,classes=classes)
    for h in sorted(set(u)):
        test=u==h
        b,p=templates(cells,sorted(set(u)-{h}),classes)
        scores=matches(basis[test],power[test],b,p)
        record={k:float((classes[z.argmax(1)]==y[test]).mean()) for k,z in scores.items()}
        stats.append(record)
        payload.update({f"h{h}_{k}":z for k,z in scores.items()})
    cost = clock()-start
    means={a:float(np.mean([r[a] for r in stats])) for a in ARMS}
    specific=all(means["ordered"]-means[a]>=.02-1e-10 and sum(r["ordered"]>r[a] for r in stats)>=3
                 for a in ("order_free","power"))
    projected=(split-start)*6900/880+(clock()-split)*30/4
    result=dict(people=stats,means=means,wall_cpu=cost.tolist(),extract_wall_cpu=(split-start).tolist(),
                projected_wall_cpu=projected.tolist(),specific=bool(specific),
                feasible=bool(means["ordered"]>1/11 and projected[1]<720))
    save(OUT/"source.json",result)
    with (OUT/"source.npz").open("xb") as f: np.savez_compressed(f,**payload)
    print(result,flush=True)


if __name__=="__main__": source_screen()
