"""Estimate repeatability of a timing contrast on training recordings only."""
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch

PROJECT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT/"research/cloud_20261128_echo_adaptation"))
import worker as native

def displacement(a,b):
    cost=1-a@b.T
    n=len(a)
    d=np.full((n+1,n+1),np.inf)
    previous=np.zeros((n,n),dtype=int)
    d[0,0]=0
    for i in range(n):
        for j in range(max(0,i-3),min(n,i+4)):
            options=(d[i,j],d[i,j+1],d[i+1,j])
            step=np.argmin(options)
            d[i+1,j+1]=options[step]+cost[i,j]
            previous[i,j]=step
    path=[[] for _ in range(n)]
    i=j=n-1
    while i>=0 and j>=0:
        path[i].append(abs(j-i))
        step=previous[i,j]
        i-=int(step!=2)
        j-=int(step!=1)
    assert i==j==-1 and all(path)
    return np.array([np.mean(v) for v in path])

def main():
    native.setup()
    start=time.monotonic(),time.process_time()
    with np.load(native.IDS) as z:
        src=np.isin(z["users"],[3,4,5,6])
        ids,u,y=z["ids"][src],z["users"][src],z["labels"][src]
    rng=np.random.default_rng(native.SEED)
    chosen={(c,v):rng.choice(ids[(y==c)&(u==v)],4,replace=False) for c in range(12) for v in np.unique(u[y==c])}
    sample=np.concatenate(list(chosen.values()))
    assert len(set(sample))==len(sample)
    raw=np.load(native.DATA,mmap_mode="r")
    p=native.ROOT/"base/h1/best.pt"
    ref=json.loads((PROJECT/"results/cloud_20261128_echo_adaptation/BLIND_AUDIT.json").read_text())[0]
    assert ref["arm"]=="original" and ref["held"]==1 and native.sha(p)==ref["model"]
    model=native.make_model("gap",native.SEED)
    model.load_state_dict(torch.load(p,map_location="cpu",weights_only=False)["model"])
    model.eval()
    segments=[]
    error=0
    with torch.no_grad():
        for i in range(0,len(sample),64):
            batch=native.batch(raw,sample[i:i+64],"clean")
            seq=model.feature_extractor(batch.transpose(1,2))
            assert seq.shape[-1]==90
            blocks=seq.reshape(len(batch),-1,15,6).mean(-1).transpose(1,2)
            error=max(error,float((model.head(blocks.mean(1))-model(batch)).abs().max()))
            segments.extend(torch.nn.functional.normalize(blocks,dim=2).double().numpy())
    assert error<=1e-4
    look=dict(zip(sample,segments))
    profiles=[]
    for s in (0,2):
        contrast=[]
        for c in range(12):
            people=np.unique(u[y==c])
            differences=[]
            for v,w in zip(people,np.roll(people,-1)):
                a=look[chosen[c,v][s]]
                differences.append(displacement(a,look[chosen[c,w][s+1]])-displacement(a,look[chosen[c,v][s+1]]))
            mean=np.mean(differences,axis=0)
            contrast.extend(mean-mean.mean())
        profiles.append(contrast)
    lengths=np.linalg.norm(profiles,axis=1)
    cosine=float(np.dot(*profiles)/lengths.prod()) if lengths.min()>0 else 0
    print(json.dumps(dict(source_users=[3,4,5,6],records=len(sample),cells=len(chosen),classes=12,norms=lengths.tolist(),
        profile_cosine=cosine,passes_feasibility=bool(lengths.min()>0 and cosine>0),max_native_output_error=error,
        sample_sha256=hashlib.sha256(sample.astype("<i8").tobytes()).hexdigest(),wall=time.monotonic()-start[0],cpu=time.process_time()-start[1]),indent=2))
if __name__=="__main__":main()
