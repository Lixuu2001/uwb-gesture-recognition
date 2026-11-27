"""Frozen group-balanced prototype experiment; no held-person score in the fit process."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
ROOT = Path("/workspace/uwb-prototypes-private")
CACHE = Path("/workspace/uwb-bit-private/production")
IDS = Path("/workspace/uwb-motif-private/production/source_ids.npz")
ARMS = ("person", "pooled", "shuffled", "single", "native")
SEED = 20261029


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def write(path, data):
    with path.open("x") as f:
        json.dump(data,f,indent=2,allow_nan=False)


def unit(x):
    norms=np.linalg.norm(x,axis=-1,keepdims=True)
    if np.any(norms==0): raise ValueError("zero embedding or center")
    return x/norms


def partition(x, groups):
    first=x[np.argmin(x@unit(x.mean(0)))]
    centers=np.stack([first,x[np.argmin(x@first)]])
    members=[np.flatnonzero(groups==g) for g in np.unique(groups)]
    if any(len(idx)%2 for idx in members): raise ValueError("odd training cell")
    for _ in range(20):
        difference=x@(centers[1]-centers[0])
        second=np.zeros(len(x),dtype=bool)
        for idx in members:
            order=np.argsort(difference[idx],kind="stable")
            second[idx[order[len(idx)//2:]]]=True
        centers=unit(np.stack([x[~second].mean(0),x[second].mean(0)]))
    return centers, second


def groups_for(u, rng):
    return {"person":u,"pooled":np.zeros_like(u),"shuffled":rng.permutation(u)}


def agreement(a,b):
    tab=np.bincount(2*a+b,minlength=4).reshape(2,2)
    def pairs(n):return np.sum(n*(n-1)/2)
    both=pairs(tab)
    sa,sb=pairs(tab.sum(1)),pairs(tab.sum(0))
    chance=sa*sb/pairs(len(a))
    denom=(sa+sb)/2-chance
    return None if denom==0 else float((both-chance)/denom)


def recurrence(x,u,y):
    rows=[]
    rng=np.random.default_rng(SEED)
    for cl in range(12):
        for held in np.unique(u[y==cl]):
            other=(y==cl)&(u!=held)
            left=np.zeros(len(y),dtype=bool)
            for who in np.unique(u[other]):
                idx=np.flatnonzero(other&(u==who))
                left[rng.permutation(idx)[:len(idx)//2]]=True
            test=x[(y==cl)&(u==held)]
            calls={a:[] for a in ARMS[:3]}
            for use in (left,other&~left):
                for a,group in groups_for(u[use],rng).items():
                    centers,_=partition(x[use],group)
                    calls[a].append((test@centers.T).argmax(1))
            row=dict(gesture=cl,training_user=int(held))
            for a,(p,q) in calls.items():
                row[a]=dict(ari=agreement(p,q),minority=[float(min(v.mean(),1-v.mean())) for v in (p,q)])
            rows.append(row)
    return rows


def run(stage):
    pilot=stage=="pilot"
    dest=ROOT/stage
    dest.mkdir(exist_ok=False)
    assert sha(IDS)=="d932f8910326ebf9c114c36e90026e5bf1cf8fdc71233816c9b389dabe3bdc50"
    with np.load(IDS) as z: ids,u,y=z["ids"],z["users"],z["labels"]
    assert len(np.unique(ids))==len(ids)==6900 and set(u)==set(range(1,7))
    ref=json.loads((PROJECT/"results/cloud_20261128_bit_error_dependence/BLIND_AUDIT.json").read_text())
    for h in ([1] if pilot else range(1,7)):
        path=CACHE/f"features{h}.npz"
        assert sha(path)==ref[h-1]["hashes"]["features"]
        train=~np.isin(u,[h,h%6+1])
        who,target,train_ids=u[train],y[train],ids[train]
        rng=np.random.default_rng(SEED)
        with np.load(path) as z:
            for key,expect in (("train",train_ids),("validation",ids[u==h%6+1]),("test",ids[u==h])):
                np.testing.assert_array_equal(z[key],expect)
            start=time.process_time()
            x=unit(z["train_x"].astype(float))
            if pilot:
                pick=np.sort(np.concatenate([rng.choice(np.flatnonzero((target==c)&(who==w)),20,replace=False)
                        for c in range(12) for w in np.unique(who[target==c])]))
                x,who,target,train_ids=x[pick],who[pick],target[pick],train_ids[pick]
            state=dict(train=train_ids,validation=z["validation"])
            for a in ARMS[:-1]:
                state[a]=[]
                if a!="single":
                    state[a+"_groups"]=np.empty(len(x),dtype=int)
                    state[a+"_second"]=np.empty(len(x),dtype=bool)
            for c in range(12):
                use=target==c
                xc=x[use]
                state["single"].append(unit(xc.mean(0))[None,:])
                for a,group in groups_for(who[use],rng).items():
                    centers,second=partition(xc,group)
                    state[a].append(centers)
                    state[a+"_groups"][use]=group
                    state[a+"_second"][use]=second
            fit_cpu=time.process_time()-start
            begin=time.process_time()
            rows=recurrence(x,who,target)
            diagnostic_cpu=time.process_time()-begin
            begin=time.process_time()
            tx=x if pilot else unit(z["test_x"].astype(float))
            out=dict(test=train_ids if pilot else z["test"])
            for a in ARMS[:-1]:
                centers=np.stack(state[a])
                out[a]=(tx@centers.reshape(-1,tx.shape[1]).T).reshape(len(tx),12,-1).max(2)
            if not pilot: out["native"]=z["test_logits"]
            infer_cpu=time.process_time()-begin
            np.savez_compressed(dest/f"heads{h}.npz",**state)
            np.savez_compressed(dest/f"blind{h}.npz",**out)
            write(dest/f"diagnostic{h}.json",rows)
            write(dest/f"time{h}.json",dict(train=len(x),fit_cpu=fit_cpu,diagnostic_cpu=diagnostic_cpu,infer_cpu=infer_cpu))


def audit():
    prod,replay=ROOT/"production",ROOT/"replay"
    with np.load(IDS) as z: ids,u,y=z["ids"],z["users"],z["labels"]
    manifest={}
    for h in range(1,7):
        for stem in ("heads","blind"):
            name=f"{stem}{h}.npz"
            with np.load(prod/name) as first,np.load(replay/name) as other:
                assert set(first)==set(other)
                for k in first: np.testing.assert_array_equal(first[k],other[k])
            manifest[name]=sha(prod/name)
        assert sha(prod/f"diagnostic{h}.json")==sha(replay/f"diagnostic{h}.json")
        target=y[~np.isin(u,[h,h%6+1])]
        with np.load(prod/f"heads{h}.npz") as m,np.load(prod/f"blind{h}.npz") as out,np.load(CACHE/f"features{h}.npz") as z:
            np.testing.assert_array_equal(out["test"],ids[u==h])
            np.testing.assert_array_equal(m["train"],z["train"])
            tx=unit(z["test_x"].astype(float))
            for a in ARMS[:-1]:
                preds=[]
                for c,centers in enumerate(m[a]):
                    if a!="single":
                        g=m[a+"_groups"][target==c]
                        sel=m[a+"_second"][target==c]
                        assert all(sum(sel[g==v])*2==sum(g==v) for v in np.unique(g))
                    d=np.stack([np.square(tx-center).sum(1) for center in centers])
                    preds.append(1-d.min(0)/2)
                logits=np.column_stack(preds)
                np.testing.assert_allclose(logits,out[a],atol=1e-12,rtol=0)
                np.testing.assert_array_equal(logits.argmax(1),out[a].argmax(1))
            np.testing.assert_array_equal(out["native"],z["test_logits"])
    write(ROOT/"AUDIT.json",manifest)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["pilot","production","replay","audit"])
    action=parser.parse_args().action
    if action=="audit":audit()
    else:run(action)
