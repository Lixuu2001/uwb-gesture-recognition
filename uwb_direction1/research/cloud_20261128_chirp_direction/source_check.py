"""Fixed slow-time chirplet contrast and cross-person source-only repeatability."""
import json
from pathlib import Path
import hashlib
import time
import numpy as np

RAW=Path("/workspace/uwb-range-private/X_clutterremoved.npy")
IDS=Path("/workspace/uwb-motif-private/production/source_ids.npz")
T=np.arange(-8,9)
PHASE=2*np.pi*(.2*T+np.array([.0125,-.0125])[:,None]*T**2/2)
FILTERS=np.hanning(17)*np.exp(-1j*PHASE)

def contrast(frames):
    resp=(frames-frames.mean(-1,keepdims=True))@FILTERS.T
    power=np.abs(resp)**2
    return power

def asymmetry(power):
    den=power.sum(-1)
    return (power[...,0]-power[...,1])/np.where(den>0,den,1)

def profile(x):
    windows=np.lib.stride_tricks.sliding_window_view(x,17,axis=1)[:,0:65:8]
    power=contrast(windows).reshape(3,9,7,27,2).mean(3)
    return asymmetry(power).ravel()

def cosines(x,y,u,classes):
    people=np.unique(u)
    means=np.array([[x[(u==who)&(y==c)].mean(0) for c in classes] for who in people])
    vectors=(means-means.mean(1,keepdims=True)).reshape(len(people),-1)
    other=(vectors.sum(0)-vectors)/(len(people)-1)
    return np.sum(vectors*other,axis=1)/(np.linalg.norm(vectors,axis=1)*np.linalg.norm(other,axis=1))

def main():
    t=time.monotonic(),time.process_time()
    def sha(p):
        with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
    assert sha(RAW)=="3004e7a2aa44cb4ffd763a6ef3bf30c85d2b7dc0499140c195c48fa3ed6ce519"
    assert sha(IDS)=="d932f8910326ebf9c114c36e90026e5bf1cf8fdc71233816c9b389dabe3bdc50"
    wave=np.cos(PHASE[0])
    generated=asymmetry(contrast(np.stack([wave,wave[::-1],np.cos(PHASE[1]),np.cos(2*np.pi*.2*T)])))
    assert generated[0]>0 and generated[1]<0 and generated[2]<0 and abs(generated[3])<1e-9
    with np.load(IDS) as z:
        use=np.isin(z["users"],[3,4,5,6])
        ids,u,y=z["ids"][use],z["users"][use],z["labels"][use]
    rng=np.random.default_rng(20261029)
    common=sorted(set.intersection(*(set(y[u==v]) for v in np.unique(u))))
    choose=np.concatenate([rng.choice(np.where((u==v)&(y==c))[0],20,replace=False) for v in np.unique(u) for c in common])
    ids,u,y=ids[choose],u[choose],y[choose]
    raw=np.load(RAW,mmap_mode="r")
    x=np.stack([profile(raw[i].astype(float)) for i in ids])
    shuffled=y.copy()
    rng=np.random.default_rng(20261029)
    for who in np.unique(u): shuffled[u==who]=rng.permutation(y[u==who])
    actual,sham=[cosines(x,target,u,common) for target in (y,shuffled)]
    assert np.isfinite(actual).all() and np.isfinite(sham).all()
    print(json.dumps(dict(source_users=[3,4,5,6],samples=len(ids),common_classes=list(map(int,common)),
        generated=generated.tolist(),source_cosines=actual.tolist(),permuted_cosines=sham.tolist(),
        mean=actual.mean(),permuted_mean=sham.mean(),passed=bool(sum(actual>0)>=3 and actual.mean()>sham.mean()),
        ids_sha256=hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest(),wall=time.monotonic()-t[0],cpu=time.process_time()-t[1]),indent=2))

if __name__=="__main__": main()
