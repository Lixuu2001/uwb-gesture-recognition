"""Frozen fast-time features, fold-local ridge heads and blind reproducibility checks."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

from feasibility import IDS, RAW, K, L

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "tools"))
from second_order_core import fit_family, score

ROOT = Path("/workspace/uwb-bispec-private")
CACHE = Path("/workspace/uwb-bit-private/production")
SEED = 20261029
index = np.linspace(0, len(K)-1, 48, dtype=int)
k, l = K[index], L[index]
ARMS = ("change","magnitude","randomized","current","gap_head","native")


def digest(p):
    with p.open("rb") as source:
        return hashlib.file_digest(source,"sha256").hexdigest()


def save(path, obj):
    with path.open("x") as f:
        json.dump(obj,f,indent=2,allow_nan=False)


def unit_phase(z):
    n=np.abs(z)
    return z/np.where(n>0,n,1)


def triads(f):
    return f[...,k]*f[...,l]*f[...,k+l].conj()


def pool(z):
    return np.concatenate([part.mean(axis=1).ravel() for part in np.array_split(z,3,axis=1)])


def complex_pool(z):
    return np.r_[pool(z.real),pool(z.imag)]


def features(x, sample_id):
    f=np.fft.rfft(x.astype(np.float64),axis=-1)
    b=triads(f)
    q=b[:,1:]*b[:,:-1].conj()
    norm=np.linalg.norm(q,axis=-1,keepdims=True)
    q=q/np.where(norm>0,norm,1)
    mag=np.abs(q)
    rng=np.random.default_rng([SEED,int(sample_id)])
    rotation=np.exp(1j*rng.uniform(-np.pi,np.pi,size=f.shape))
    rotation[...,0]=1
    # Multiplication by unit-modulus rotations preserves every Fourier magnitude.
    rot=triads(rotation)
    randomized=q*rot[:,1:]*rot[:,:-1].conj()
    return (pool(mag),complex_pool(q),complex_pool(randomized),
            complex_pool(mag*unit_phase(b[:,1:])))


def design(gap_feat, desc, arm, rows):
    if arm=="gap_head":
        return gap_feat.astype(np.float64)
    pieces=[gap_feat,desc["magnitude"][rows]]
    if arm!="magnitude": pieces.append(desc[arm][rows])
    return np.column_stack(pieces).astype(np.float64)


def execute(stage):
    folder=ROOT/stage
    folder.mkdir(exist_ok=False)
    assert digest(IDS)=="d932f8910326ebf9c114c36e90026e5bf1cf8fdc71233816c9b389dabe3bdc50"
    assert digest(RAW)=="3004e7a2aa44cb4ffd763a6ef3bf30c85d2b7dc0499140c195c48fa3ed6ce519"
    raw=np.load(RAW,mmap_mode="r")
    with np.load(IDS) as z:
        ids,u,y=z["ids"],z["users"],z["labels"]
    assert len(set(ids))==len(ids)==6900 and set(u)==set(range(1,7))
    sample=ids
    pilot=stage=="pilot"
    if pilot:
        rng=np.random.default_rng(SEED)
        sample=np.concatenate([rng.choice(ids[u==v],24,replace=False) for v in (3,4,5,6)])
    start=time.monotonic(),time.process_time()
    names=("magnitude","change","randomized","current")
    desc={a:np.stack(v) for a,v in zip(names,zip(*(features(raw[i],i) for i in sample)))}
    timing={"descriptor_wall":time.monotonic()-start[0],"descriptor_cpu":time.process_time()-start[1]}
    assert all(np.isfinite(v).all() for v in desc.values())
    np.savez(folder/"descriptors.npz",ids=sample,**desc)
    pos={int(i):j for j,i in enumerate(sample)}
    original={int(i):j for j,i in enumerate(ids)}
    sources=json.loads((PROJECT/"results/cloud_20261128_bit_error_dependence/BLIND_AUDIT.json").read_text())
    for h in ([1] if pilot else range(1,7)):
        p=CACHE/f"features{h}.npz"
        assert digest(p)==sources[h-1]["hashes"]["features"]
        with np.load(p) as z:
            train,test,val=z["train"],z["test"],z["validation"]
            np.testing.assert_array_equal(train,ids[~np.isin(u,[h,h%6+1])])
            np.testing.assert_array_equal(test,ids[u==h])
            np.testing.assert_array_equal(val,ids[u==h%6+1])
            gx=z["train_x"]
            if pilot:
                mask=np.isin(train,sample)
                train=train[mask]
                gx=gx[mask]
                test=train
                tx=gx
            else: tx=z["test_x"]
            tr=np.array([pos[i] for i in train]);te=np.array([pos[i] for i in test])
            ix=np.array([original[i] for i in train])
            state=dict(train=train,test=test,validation=val)
            outputs={"test":test}
            costs={}
            for a in ARMS[:-1]:
                start=time.process_time()
                x=design(gx,desc,a,tr)
                mean,scale,bias,ws=fit_family(x,y[ix],u[ix],[.1])
                costs[a]={"fit_cpu":time.process_time()-start}
                start=time.process_time()
                outputs[a]=score(design(tx,desc,a,te),mean,scale,bias,ws[0])
                costs[a]["infer_cpu"]=time.process_time()-start
                for suffix,v in zip(("mean","scale","bias","coef"),(mean,scale,bias,ws[0])):
                    state[a+"_"+suffix]=v
            if not pilot: outputs["native"]=z["test_logits"]
            assert all(np.isfinite(v).all() for v in outputs.values())
            np.savez_compressed(folder/f"heads{h}.npz",**state)
            np.savez_compressed(folder/f"blind{h}.npz",**outputs)
            timing[f"h{h}"]=costs
    save(folder/"times.json",timing)


def audit():
    train,replay=ROOT/"production",ROOT/"replay"
    records={}
    for p in sorted(train.glob("*.npz")):
        with np.load(p) as a,np.load(replay/p.name) as b:
            assert set(a)==set(b)
            for key in a: np.testing.assert_array_equal(a[key],b[key])
        records[p.name]=digest(p)
    assert len(records)==13
    with np.load(train/"descriptors.npz") as data:
        pos={i:j for j,i in enumerate(data["ids"])}
        desc={k:data[k] for k in ("magnitude","change","randomized","current")}
        for h in range(1,7):
            with np.load(CACHE/f"features{h}.npz") as z,np.load(train/f"blind{h}.npz") as blind,np.load(train/f"heads{h}.npz") as model:
                np.testing.assert_array_equal(blind["test"],z["test"])
                te=[pos[i] for i in z["test"]]
                for a in ARMS[:-1]:
                    x=design(z["test_x"],desc,a,te)
                    pred=(x/model[a+"_scale"])@model[a+"_coef"]+model[a+"_bias"]-(model[a+"_mean"]/model[a+"_scale"])@model[a+"_coef"]
                    np.testing.assert_allclose(pred,blind[a],rtol=0,atol=1e-8)
                    np.testing.assert_array_equal(pred.argmax(1),blind[a].argmax(1))
                np.testing.assert_array_equal(blind["native"],z["test_logits"])
    save(ROOT/"AUDIT.json",records)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["pilot","production","replay","audit"])
    stage=p.parse_args().stage
    if stage=="audit":audit()
    else:execute(stage)
