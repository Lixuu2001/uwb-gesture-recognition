"""Moment-matched Gamma reference and empirical intensity tails on held people."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.signal import hilbert
from scipy.special import gammaincc
from scipy.stats import gamma

PROJECT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT/"tools"))
from second_order_core import fit_family, score

RAW=Path("/workspace/uwb-range-private/X_clutterremoved.npy")
IDS=Path("/workspace/uwb-motif-private/production/source_ids.npz")
CACHE=Path("/workspace/uwb-bit-private/production")
ROOT=Path("/workspace/uwb-intensity-tails")
TAU=np.array([.5,1.,2.,4.])
HEADS=("tail","gamma","moments","shuffled","pooled","standalone")
CONTROL=("gamma","moments","shuffled","pooled","native")
ARMS=(*HEADS,"native")


def sha(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()


def write(p,obj):
    with p.open("x") as f: json.dump(obj,f,indent=2,allow_nan=False)


def clock():
    return np.array([time.monotonic(),time.process_time()])


def bands(z):
    return z.reshape(*z.shape[:3],7,27,*z.shape[4:]).mean(axis=4)


def extract(raw, ids):
    moments,reference,residual=[],[],[]
    for i in range(0,len(ids),24):
        x=np.asarray(raw[ids[i:i+24]],dtype=float)
        power=abs(hilbert(x,axis=-1))**2
        power=power.reshape(len(x),3,3,30,189)
        mean=power.mean(axis=3)
        overall=mean.mean((2,3),keepdims=True)
        ratio=np.divide(mean,overall,out=np.zeros_like(mean),where=overall>0)
        cv2=np.divide(power.var(axis=3),mean**2,out=np.zeros_like(mean),where=mean>0)
        shape=1/np.clip(cv2,1/1000,1/.05)
        expected=gammaincc(shape[...,None],shape[...,None]*TAU)
        expected[mean==0]=0.
        actual=np.stack([(power>t*mean[:,:,:,None,:]).mean(axis=3) for t in TAU],axis=-1)
        moments.append(bands(np.stack((np.log1p(ratio),np.log1p(cv2)),axis=-1)))
        reference.append(bands(expected))
        residual.append(bands(actual-expected))
    return dict(moments=np.concatenate(moments),gamma=np.concatenate(reference),residual=np.concatenate(residual))


def shuffle(residual, ids):
    z=residual.reshape(len(ids),3,21,4)
    out=np.empty_like(z)
    for i,idx in enumerate(ids):
        for view in range(3):
            order=np.random.default_rng([20261029,int(idx),view]).permutation(21)
            out[i,view]=z[i,view,order]
    return out.reshape(residual.shape)


def combine(arm,gap,bank,idx):
    if arm=="pooled":return gap
    blocks=[] if arm=="standalone" else [gap]
    blocks.append(bank["moments"][idx].reshape(len(idx),-1))
    if arm!="moments":blocks.append(bank["gamma"][idx].reshape(len(idx),-1))
    if arm in ("tail","shuffled","standalone"):
        key="shuffled" if arm=="shuffled" else "residual"
        blocks.append(bank[key][idx].reshape(len(idx),-1))
    return np.column_stack(blocks)


def run(phase):
    start=clock()
    dest=ROOT/phase
    dest.mkdir(parents=True,exist_ok=False)
    pilot=phase=="pilot"
    assert sha(RAW)=="3004e7a2aa44cb4ffd763a6ef3bf30c85d2b7dc0499140c195c48fa3ed6ce519"
    assert sha(IDS)=="d932f8910326ebf9c114c36e90026e5bf1cf8fdc71233816c9b389dabe3bdc50"
    refs=json.loads((PROJECT/"results/cloud_20261128_bit_error_dependence/BLIND_AUDIT.json").read_text())
    raw=np.load(RAW,mmap_mode="r")
    timings=[]
    with np.load(IDS) as z:
        ids,users=z["ids"],z["users"]
        assert len(np.unique(ids))==6900 and set(users)==set(range(1,7))
        sub=np.arange(len(ids))
        if pilot:
            src=sub[users>2]
            y=z["labels"][src]
            cells=[src[(users[src]==p)&(y==g)] for p in range(3,7) for g in range(12)]
            cells=[c for c in cells if len(c)]
            sub=np.sort(np.concatenate([c[:220//len(cells)+int(k<220%len(cells))] for k,c in enumerate(cells)]))
        begin=clock()
        bank=extract(raw,ids[sub])
        bank["shuffled"]=shuffle(bank["residual"],ids[sub])
        extraction=clock()-begin
        if not pilot:
            np.savez_compressed(dest/"features.npz",ids=ids,**{k:v for k,v in bank.items() if k!="shuffled"})
        for h in ([1] if pilot else range(1,7)):
            train=np.flatnonzero(~np.isin(users,[h,h%6+1]))
            te=np.flatnonzero(users==h)
            va=np.flatnonzero(users==h%6+1)
            path=CACHE/f"features{h}.npz"
            assert sha(path)==refs[h-1]["hashes"]["features"]
            with np.load(path) as gap:
                for key,ix in (("train",train),("test",te),("validation",va)):
                    np.testing.assert_array_equal(gap[key],ids[ix])
                gaptrain=gap["train_x"]
                if pilot:
                    take=np.searchsorted(train,sub)
                    np.testing.assert_array_equal(train[take],sub)
                    train=sub
                    ix=ti=np.arange(len(sub))
                    gaptrain=gaptrain[take]
                    gaptest=gaptrain
                else:
                    ix,ti=train,te
                    gaptest=gap["test_x"]
                y=z["labels"][train]
                state={}
                t=clock()
                for a in HEADS:
                    x=combine(a,gaptrain,bank,ix)
                    mean,scale,bias,coef=fit_family(x,y,users[train],[.1])
                    for k,v in zip(("mean","scale","bias","coef"),(mean,scale,bias,coef[0])):state[a+"_"+k]=v
                split=clock()
                preds={a:score(combine(a,gaptest,bank,ti),*(state[a+"_"+k] for k in ("mean","scale","bias","coef"))) for a in HEADS}
                timings.append(dict(fit=(split-t).tolist(),inference=(clock()-split).tolist()))
                if not pilot:
                    np.savez_compressed(dest/f"head{h}.npz",train=ids[train],validation=ids[va],**state)
                    np.savez_compressed(dest/f"blind{h}.npz",test=ids[te],native=gap["test_logits"],**preds)
    write(dest/"cost.json",dict(total=(clock()-start).tolist(),extraction=extraction.tolist(),folds=timings))


def audit():
    t=clock()
    prod=ROOT/"production"
    hashes={p.name:sha(p) for p in prod.glob("*.npz")}
    assert len(hashes)==13
    for k,v in hashes.items():assert sha(ROOT/"replay"/k)==v
    with np.load(prod/"features.npz") as b,np.load(IDS) as z:
        ids,users=z["ids"],z["users"]
        np.testing.assert_array_equal(ids,b["ids"])
        bank={k:b[k] for k in ("moments","gamma","residual")}
        bank["shuffled"]=shuffle(bank["residual"],ids)
        original=bank["residual"].reshape(len(ids),3,21,4)
        shuffled=bank["shuffled"].reshape(original.shape)
        np.testing.assert_array_equal(np.sort(original,axis=2),np.sort(shuffled,axis=2))
        raw=np.load(RAW,mmap_mode="r")
        row=np.flatnonzero(users==3)[0]
        frame=raw[ids[row],0].astype(float)
        f=np.exp(-2j*np.pi*np.outer(np.arange(189),np.arange(189))/189)
        spec=frame@f
        spec[:,1:95]*=2
        spec[:,95:]=0
        power=abs(spec@f.conj()/189)**2
        vals=[]
        for v in power[:30,:27].T:
            mean=v.mean()
            cv2=v.var()/mean**2
            shape=np.clip(1/cv2,.05,1000.)
            theory=gamma.sf(TAU,a=shape,scale=1/shape)
            obs=(v[:,None]>mean*TAU).mean(0)
            vals.append(np.r_[np.log1p(mean/power.mean()),np.log1p(cv2),theory,obs-theory])
        check=np.concatenate([bank[k][row,0,0,0] for k in ("moments","gamma","residual")])
        np.testing.assert_allclose(check,np.mean(vals,axis=0),rtol=1e-10,atol=1e-11)
        for h in range(1,7):
            ix=np.flatnonzero(users==h)
            with np.load(prod/f"head{h}.npz") as st,np.load(prod/f"blind{h}.npz") as pred,np.load(CACHE/f"features{h}.npz") as gap:
                for k in ("train","validation"):np.testing.assert_array_equal(st[k],gap[k])
                np.testing.assert_array_equal(pred["test"],ids[ix])
                np.testing.assert_array_equal(pred["native"],gap["test_logits"])
                for a in HEADS:
                    w=st[a+"_coef"]/st[a+"_scale"][:,None]
                    actual=combine(a,gap["test_x"],bank,ix)@w+(st[a+"_bias"]-st[a+"_mean"]@w)
                    np.testing.assert_allclose(actual,pred[a],rtol=0,atol=1e-9)
                    np.testing.assert_array_equal(actual.argmax(1),pred[a].argmax(1))
    write(ROOT/"audit.json",hashes)
    write(ROOT/"audit.cost.json",dict(total=(clock()-t).tolist()))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("pilot","production","replay","audit"))
    mode=parser.parse_args().phase
    if mode=="audit":audit()
    else:run(mode)
