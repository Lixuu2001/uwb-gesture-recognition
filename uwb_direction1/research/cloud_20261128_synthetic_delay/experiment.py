"""Synthetic propagation pretraining, matched controls, frozen six-person readouts."""
import argparse
import copy
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from scipy.ndimage import convolve1d

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "tools"))
from second_order_core import fit_family, score

SEED = 20261029
ROOT = Path("/workspace/uwb-delay-pretraining")
RAW = Path("/workspace/uwb-range-private/X_clutterremoved.npy")
IDS = Path("/workspace/uwb-motif-private/production/source_ids.npz")
CACHE = Path("/workspace/uwb-bit-private/production")
NETS = ("ordered", "shuffled", "random")
BANKS = (*NETS, "lag")
HEADS = (*BANKS, "pooled", "standalone")
CONTROL = ("shuffled", "random", "lag", "pooled", "native")
ARMS = (*HEADS, "native")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def clock():
    return np.array([time.monotonic(), time.process_time()])


def standard(power):
    v = np.log1p(power / np.maximum(power.mean(axis=-1, keepdims=True), 1e-8))
    return ((v - v.mean(axis=-1, keepdims=True)) /
            np.maximum(v.std(axis=-1, keepdims=True), 1e-8)).astype(np.float32)


def synth(rng, n):
    labels = rng.permutation(np.tile(np.arange(7), n//7))
    kernel = np.exp(-np.arange(-6, 7)**2/8.)
    wave = convolve1d(rng.standard_normal((n,120)), kernel/kernel.sum(), axis=1)
    wave = (wave - wave.mean(1,keepdims=True))/wave.std(1,keepdims=True)
    k = 15 + np.arange(90)[None,None,:] - (np.arange(9)-4)[None,:,None]*(labels-3)[:,None,None]
    traces = wave[np.arange(n)[:,None,None], k]
    field = rng.uniform(.5,1.5,size=(n,9,1))*traces + rng.normal(0,.35,size=traces.shape)
    actual = standard(np.exp(np.clip(field,-5,5)))
    perm = rng.random((n,9)).argsort(axis=1)
    shuffled = actual[np.arange(n)[:,None], perm]
    return torch.from_numpy(actual[:,None]), torch.from_numpy(shuffled[:,None]), torch.from_numpy(labels)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(1,8,(3,7),(1,2),(1,3)),nn.ReLU(),
            nn.Conv2d(8,12,(3,5),(1,2),(1,2)),nn.ReLU(),nn.AdaptiveAvgPool2d((1,3)),nn.Flatten())
        self.output = nn.Linear(36,7)

    def forward(self,x):
        return self.output(self.features(x))


def pretrain(steps):
    torch.manual_seed(SEED)
    rng=np.random.default_rng(SEED)
    base=Encoder()
    nets={k:copy.deepcopy(base) for k in NETS}
    optim={k:torch.optim.AdamW(nets[k].parameters(),lr=.003,weight_decay=.01) for k in NETS[:2]}
    logs=[]
    for _ in range(steps):
        ordered,shuffled,y=synth(rng,56)
        row=[]
        for a,x in zip(NETS[:2],(ordered,shuffled)):
            optim[a].zero_grad()
            loss=nn.functional.cross_entropy(nets[a](x),y)
            loss.backward()
            optim[a].step()
            row.append(loss.item())
        logs.append(row)
    return nets, np.array(logs)


def synthetic_check(nets):
    ordered, shuffled, y=synth(np.random.default_rng([SEED,1]),560)
    with torch.no_grad():
        return {a:[float((net(x).argmax(1)==y).double().mean()) for x in (ordered,shuffled)] for a,net in nets.items()}


def lag_features(z):
    result=[]
    for start in (0,30,60):
        center=np.arange(start+3,start+27)
        for dt in range(-3,4):
            result.append((z[:,:,:-1,center]*z[:,:,1:,center+dt]).mean(axis=(-1,-2)))
    return np.stack(result,axis=-1).reshape(len(z),-1)


def extract(raw, ids, nets):
    banks={k:[] for k in BANKS}
    with torch.no_grad():
        for first in range(0,len(ids),32):
            record=raw[ids[first:first+32]]
            power=np.square(record,dtype=np.float64).reshape(-1,3,90,9,21).mean(-1)
            z=standard(power.transpose(0,1,3,2))
            obs=torch.from_numpy(np.ascontiguousarray(z.reshape(-1,1,9,90)))
            for a in NETS:
                banks[a].append(nets[a].features(obs).numpy().reshape(len(record),-1))
            banks["lag"].append(lag_features(z))
    return {k:np.concatenate(v) for k,v in banks.items()}


def inputs(a,gap,bank,idx):
    if a=="standalone":
        return bank["ordered"][idx]
    if a=="pooled":
        return gap
    return np.column_stack((gap,bank[a][idx]))


def run(mode):
    t0=clock()
    dest=ROOT/mode
    dest.mkdir(exist_ok=False,parents=True)
    assert sha(RAW)=="3004e7a2aa44cb4ffd763a6ef3bf30c85d2b7dc0499140c195c48fa3ed6ce519"
    assert sha(IDS)=="d932f8910326ebf9c114c36e90026e5bf1cf8fdc71233816c9b389dabe3bdc50"
    refs=json.loads((PROJECT/"results/cloud_20261128_bit_error_dependence/BLIND_AUDIT.json").read_text())
    raw=np.load(RAW,mmap_mode="r")
    pilot=mode=="pilot"
    with np.load(IDS) as roles:
        ids,users=roles["ids"],roles["users"]
        assert len(np.unique(ids))==6900 and set(users)==set(range(1,7))
        t=clock()
        nets,logs=pretrain(8 if pilot else 128)
        training=clock()-t
        t=clock()
        if pilot:
            source=np.flatnonzero(users>2)
            lab=roles["labels"][source]
            cells=[source[(users[source]==u)&(lab==g)] for u in range(3,7) for g in range(12)]
            cells=[group for group in cells if len(group)]
            take=np.sort(np.concatenate([group[:220//len(cells)+int(k<220%len(cells))] for k,group in enumerate(cells)]))
        else:
            take=np.arange(len(ids))
        bank=extract(raw,ids[take],nets)
        extraction=clock()-t
        if not pilot:
            np.savez_compressed(dest/"banks.npz",ids=ids,**bank)
            state={a+"_"+k:v.numpy() for a in NETS for k,v in nets[a].state_dict().items()}
            np.savez(dest/"synthetic.npz",losses=logs,**state)
            write(dest/"pretext.json",synthetic_check(nets))
        timings=[]
        for h in ([1] if pilot else range(1,7)):
            train=np.flatnonzero(~np.isin(users,[h,h%6+1]))
            test=np.flatnonzero(users==h)
            val=np.flatnonzero(users==h%6+1)
            p=CACHE/f"features{h}.npz"
            assert sha(p)==refs[h-1]["hashes"]["features"]
            with np.load(p) as cached:
                for k,ix in (("train",train),("test",test),("validation",val)):
                    np.testing.assert_array_equal(cached[k],ids[ix])
                gaptrain=cached["train_x"]
                if pilot:
                    sub=np.searchsorted(train,take)
                    np.testing.assert_array_equal(train[sub],take)
                    train=take
                    gaptrain=gaptrain[sub]
                    gaptest=gaptrain
                    train_bank=test_bank=np.arange(len(take))
                else:
                    train_bank,test_bank=train,test
                    gaptest=cached["test_x"]
                y=roles["labels"][train]
                state={}
                begin=clock()
                for a in HEADS:
                    x=inputs(a,gaptrain,bank,train_bank)
                    mean,scale,bias,coef=fit_family(x.astype(np.float64),y,users[train],[.1])
                    for key,v in zip(("mean","scale","bias","coef"),(mean,scale,bias,coef[0])):
                        state[a+"_"+key]=v
                split=clock()
                pred={a:score(inputs(a,gaptest,bank,test_bank),*(state[a+"_"+v] for v in ("mean","scale","bias","coef"))) for a in HEADS}
                stop=clock()
                timings.append(dict(fit=(split-begin).tolist(),inference=(stop-split).tolist()))
                if not pilot:
                    np.savez_compressed(dest/f"head{h}.npz",train=ids[train],validation=ids[val],**state)
                    np.savez_compressed(dest/f"blind{h}.npz",test=ids[test],native=cached["test_logits"],**pred)
    write(dest/"cost.json",dict(total=(clock()-t0).tolist(),pretraining=training.tolist(),
          extraction=extraction.tolist(),folds=timings,torch=str(torch.__version__),numpy=np.__version__))


def audit():
    t=clock()
    prod=ROOT/"production"
    files=sorted([*prod.glob("*.npz"),prod/"pretext.json"])
    assert len(files)==15
    hashes={p.name:sha(p) for p in files}
    for k,val in hashes.items(): assert sha(ROOT/"replay"/k)==val
    with np.load(IDS) as roles,np.load(prod/"banks.npz") as bank,np.load(prod/"synthetic.npz") as syn:
        ids,users=roles["ids"],roles["users"]
        np.testing.assert_array_equal(ids,bank["ids"])
        nets={}
        for a in NETS:
            net=Encoder()
            net.load_state_dict({k:torch.from_numpy(syn[a+"_"+k]) for k in net.state_dict()})
            nets[a]=net
        subset=np.flatnonzero(users>2)[:5]
        testbanks=extract(np.load(RAW,mmap_mode="r"),ids[subset],nets)
        for a in BANKS: np.testing.assert_allclose(testbanks[a],bank[a][subset],rtol=1e-5,atol=1e-6)
        for h in range(1,7):
            test=np.flatnonzero(users==h)
            with np.load(prod/f"head{h}.npz") as st,np.load(prod/f"blind{h}.npz") as b,np.load(CACHE/f"features{h}.npz") as g:
                for k in ("train","validation"): np.testing.assert_array_equal(st[k],g[k])
                np.testing.assert_array_equal(b["test"],ids[test])
                np.testing.assert_array_equal(b["native"],g["test_logits"])
                for a in HEADS:
                    x=inputs(a,g["test_x"],bank,test)
                    w=st[a+"_coef"]/st[a+"_scale"][:,None]
                    recalc=x@w+(st[a+"_bias"]-st[a+"_mean"]@w)
                    np.testing.assert_allclose(recalc,b[a],rtol=0,atol=1e-9)
                    np.testing.assert_array_equal(recalc.argmax(1),b[a].argmax(1))
    write(ROOT/"audit.json",hashes)
    write(ROOT/"audit.cost.json",dict(total=(clock()-t).tolist()))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("pilot","production","replay","audit"))
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.mode=="audit": audit()
    else: run(args.mode)
