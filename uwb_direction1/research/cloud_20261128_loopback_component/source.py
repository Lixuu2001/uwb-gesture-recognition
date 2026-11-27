"""Forecast unseen rows and quantify a fixed first-order temporal component on source clips."""
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path("/workspace/uwb-loopback-private")
MATERIALS = Path("/workspace/uwb-duration-private/production/materials.npz")
RAW = Path("/workspace/uwb-range-private/X_clutterremoved.npy")
D = 0.9**np.arange(90)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def diagnostic(x):
    head = x[:,:,:4]
    future = x[:,:,4:12]
    fit = np.einsum("bvtr,t->bvr",head,D[:4]) / (D[:4] @ D[:4])
    constant = head.mean(2,keepdims=True)
    error0 = np.sum((future-constant)**2,axis=(2,3))
    error1 = np.sum((future-fit[:,:,None,:]*D[None,None,4:12,None])**2,axis=(2,3))
    power = (future**2).sum((2,3))
    gain = np.divide(error0-error1,power,out=np.zeros_like(power),where=power>0)
    vec = D/np.linalg.norm(D)
    coef = np.einsum("bvtr,t->bvr",x,vec)
    full = (x*x).sum((2,3))
    frac = np.divide((coef*coef).sum(2),full,out=np.zeros_like(full),where=full>0)
    return gain,frac,(power==0)


def check_projection():
    rng=np.random.default_rng(20261029)
    x=rng.normal(size=(90,21))
    v=D/np.linalg.norm(D)
    def remove(z):return z-v[:,None]*(v@z)
    resid=remove(x)
    np.testing.assert_allclose(v@resid,0,atol=1e-12)
    np.testing.assert_allclose(remove(resid),resid,atol=1e-12)
    np.testing.assert_allclose(remove(x+D[:,None]*rng.normal(size=21)),resid,atol=1e-12)


def run(stage):
    t,c=time.monotonic(),time.process_time()
    dest=ROOT/stage
    dest.mkdir(parents=True,exist_ok=False)
    assert sha(RAW)=="3004e7a2aa44cb4ffd763a6ef3bf30c85d2b7dc0499140c195c48fa3ed6ce519"
    assert sha(MATERIALS)==json.loads((MATERIALS.parents[1]/"AUDIT.json").read_text())["hashes"]["materials.npz"]
    with np.load(MATERIALS) as z: ids,who=z["ids"],z["people"]
    assert len(np.unique(ids))==880 and set(who)=={3,4,5,6}
    raw=np.load(RAW,mmap_mode="r")
    check_projection()
    chunks=[]
    for i in range(0,len(ids),32):
        x=raw[ids[i:i+32]].astype(float)
        chunks.append(np.stack([np.stack(diagnostic(v),axis=-1) for v in (x,x[:,:,::-1])],axis=2))
    data=np.concatenate(chunks)
    assert np.isfinite(data).all()
    np.savez_compressed(dest/"checks.npz",ids=ids,users=who,diagnostics=data)
    people=[]
    for u in np.unique(who):
        v=data[who==u]
        gain,energy=np.median(v[:,:,:,:2],axis=(0,1)).T
        people.append(dict(person=int(u),start_gain=gain[0],end_gain=gain[1],start_fraction=energy[0],end_fraction=energy[1]))
    wins=sum(p["start_gain"]>0 and p["start_gain"]>p["end_gain"] for p in people)
    mean=float(np.mean([p["start_gain"] for p in people]))
    result=dict(people=people,records=len(ids),silent_windows=int(data[:,:,:,2].sum()),mean_start=mean,
                wins=int(wins),passed=bool(wins>=3 and mean>=.05))
    (dest/"RESULT.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    (dest/"COST.json").write_text(json.dumps(dict(wall=time.monotonic()-t,cpu=time.process_time()-c),indent=2)+"\n")


if __name__=="__main__":
    assert sys.argv[1] in ("source","source_replay")
    run(sys.argv[1])
