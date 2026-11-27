"""Source-person cross-fit of smoothed transition laws on X4 range-band changes."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np

RAW=Path("/workspace/uwb-range-private/X_clutterremoved.npy")
SOURCE=Path("/workspace/uwb-duration-private/production/materials.npz")


def sha(f):
    with f.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def random_trail(s,rng):
    edges=[rng.permutation(s[1:][s[:-1]==v]).tolist() for v in range(7)]
    stack=[s[0]]
    reverse=[]
    while stack:
        outgoing=edges[stack[-1]]
        if outgoing: stack.append(outgoing.pop())
        else: reverse.append(stack.pop())
    t=np.array(reverse[::-1])
    assert (s[[0,-1]]==t[[0,-1]]).all() and len(s)==len(t)
    np.testing.assert_array_equal(np.bincount(7*s[:-1]+s[1:],minlength=49),
                                  np.bincount(7*t[:-1]+t[1:],minlength=49))
    return t


def contexts(s,k,start):
    code=np.zeros_like(s[:,start:])
    for lag in range(k,0,-1):
        code=7*code+s[:,start-lag:s.shape[1]-lag]
    return code


def fit(s):
    laws=[]
    for k in range(1,4):
        code=contexts(s,k,k)*7+s[:,k:]
        n=np.bincount(code.ravel(),minlength=7**(k+1)).reshape(-1,7)
        pseudo=.5 if k==1 else 7*np.tile(laws[-1],(7,1))
        smooth=n+pseudo
        laws.append(smooth/smooth.sum(axis=1,keepdims=True))
    return laws


def held_logp(s,laws,k):
    return np.log2(laws[k-1][contexts(s,k,3),s[:,3:]]).mean(axis=1)


def run(dest):
    begin,cpu=time.monotonic(),time.process_time()
    dest.mkdir(exist_ok=False)
    assert sha(RAW)=="3004e7a2aa44cb4ffd763a6ef3bf30c85d2b7dc0499140c195c48fa3ed6ce519"
    assert sha(SOURCE)=="1be498eecee8adc41a5fb60db64a01da1902c2771727c342d29da1ae894e2624"
    with np.load(SOURCE) as z:
        ids,users,labels=[z[k] for k in ("ids","people","labels")]
    assert len(np.unique(ids))==880 and set(users)=={3,4,5,6}
    raw=np.load(RAW,mmap_mode="r")
    symbols=[]
    for batch in np.array_split(ids,32):
        bands=np.square(raw[batch],dtype=float).reshape(-1,3,90,7,27).mean(axis=-1)
        symbols.append(abs(np.diff(bands,axis=2)).argmax(axis=-1))
    s=np.concatenate(symbols)
    rng=np.random.default_rng(20261029)
    shuffled=np.array([[random_trail(seq,rng) for seq in clip] for clip in s])
    changed=float(np.any(s!=shuffled,axis=2).mean())
    scores=np.zeros((len(s),3,2,2))
    saved={}
    for h in sorted(set(users)):
        train=users!=h
        for radar in range(3):
            pooled=fit(s[train,radar])
            for g in [-1,*np.unique(labels)]:
                laws=pooled if g==-1 else fit(s[train&(labels==g),radar])
                for k,table in enumerate(laws,1):
                    saved[f"h{h}_r{radar}_g{g}_k{k}"]=table
                if g==-1: continue
                test=~train&(labels==g)
                for j,array in enumerate([s,shuffled]):
                    seq=array[test,radar]
                    for col,k in enumerate([1,3]):
                        scores[test,radar,j,col]=held_logp(seq,laws,k)-held_logp(seq,pooled,k)
    rows=[]
    for h in sorted(set(users)):
        means=scores[users==h].mean(axis=(0,1))
        diff=means[:,1]-means[:,0]
        rows.append(dict(person=int(h),evidence=means.tolist(),intact=float(diff[0]),excess=float(diff[0]-diff[1])))
    contrast={k:dict(mean=float(np.mean([r[k] for r in rows])),wins=sum(r[k]>0 for r in rows)) for k in ("intact","excess")}
    result=dict(rows=rows,gains=contrast,changed_fraction=changed,passed=changed>=.8 and all(r["mean"]>=.01 and r["wins"]>=3 for r in contrast.values()))
    np.savez_compressed(dest/"materials.npz",ids=ids,users=users,labels=labels,symbols=s,surrogate=shuffled,scores=scores,**saved)
    (dest/"result.json").write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    (dest/"cost.json").write_text(json.dumps(dict(wall=time.monotonic()-begin,cpu=time.process_time()-cpu)))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("dest",type=Path)
    run(parser.parse_args().dest)
