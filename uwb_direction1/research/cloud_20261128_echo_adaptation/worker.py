"""One fixed adaptation pass; no held-label scoring."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
ROOT=Path('/workspace/uwb-echo-private')
DATA=Path('/workspace/uwb-range-private/X_clutterremoved.npy')
IDS=Path('/workspace/uwb-motif-private/production/source_ids.npz')
SEED=20261029
ARMS=('clean','coherent','incoherent')
sys.path[:0]=[str(PROJECT/'research/timemil_accuracy_20261029'),str(ROOT/'author')]
from adapter import make_model,StableLookahead


def dump(p,obj):
    p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(4194304),b''):h.update(chunk)
    return h.hexdigest()


def setup():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    assert torch.__version__=='2.15.0+cpu'
    expected=json.loads((PROJECT/'research/cloud_20261109_tail_outer8_production/NATIVE_DEPENDENCIES.json').read_text())['files']
    for name,digest in expected.items():
        if '/models/' in name:assert sha(ROOT/'author/models'/Path(name).name)==digest
        if name.endswith('/adapter.py'):assert sha(PROJECT/'research/timemil_accuracy_20261029/adapter.py')==digest
    assert sha(IDS)=='d932f8910326ebf9c114c36e90026e5bf1cf8fdc71233816c9b389dabe3bdc50'


def perturb(x, ids, arm):
    if arm=='clean':return x
    signs=[]
    for id_ in ids:
        rng=np.random.default_rng([SEED,int(id_)])
        polarity=rng.choice([-1,1],size=(3,1))
        if arm=='incoherent':
            flips=np.array([rng.permutation(np.repeat([-1,1],45)) for v in range(3)])
            polarity=polarity*flips
        signs.append(polarity)
    out=x.clone()
    sign=torch.from_numpy(np.asarray(signs,dtype='f'))[...,None]
    out[:,:,:,8:]+=0.2*sign*x[:,:,:,:-8]
    return out


def batch(raw,ids,arm):
    x=perturb(torch.from_numpy(np.array(raw[ids],copy=True)),ids,arm)
    x=x/x.square().mean(dim=(2,3),keepdim=True).sqrt().clamp_min(1e-8)
    return x.permute(0,2,1,3).reshape(len(ids),90,567)


@torch.no_grad()
def infer(model,raw,ids):
    model.eval()
    return torch.cat([model(batch(raw,ids[i:i+64],'clean')) for i in range(0,len(ids),64)]).numpy()


def fit(raw,ids,users,target,h,arm,dest,pilot=False):
    dest.mkdir(parents=True,exist_ok=False)
    train=np.flatnonzero(~np.isin(users,[h,h%6+1]))
    val=np.flatnonzero(users==h%6+1)
    test=np.flatnonzero(users==h)
    assert len(set(users[train]))==4 and len(set(ids))==len(ids)==6900
    model=make_model('gap',SEED)
    assert sum(p.numel() for p in model.parameters())==617612
    base=ROOT/'base'/f'h{h}'
    initial=torch.load(base/'best.pt',weights_only=False,map_location='cpu')
    model.load_state_dict(initial['model'],strict=True)
    opt=StableLookahead(model.parameters(),lr=.0001,weight_decay=.0001)
    order=torch.randperm(len(train),generator=torch.Generator().manual_seed(SEED+65)).numpy()
    if pilot:order=order[:192]
    model.train()
    log=[]
    begin=time.monotonic(),time.process_time()
    for start in range(0,len(order),64):
        ix=train[order[start:start+64]]
        before=time.monotonic(),time.process_time()
        opt.zero_grad()
        logits=model(batch(raw,ids[ix],arm))
        truth=F.one_hot(torch.as_tensor(target[ix]).long(),12).float()
        loss=F.binary_cross_entropy_with_logits(logits,truth)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        log.append([float(loss.detach()),float(norm),time.monotonic()-before[0],time.process_time()-before[1]])
    stats={'held':h,'arm':arm,'weights_start_epoch':initial['epoch'],'optimizer_steps':opt.count,
           'train_wall':time.monotonic()-begin[0],'train_cpu':time.process_time()-begin[1]}
    np.save(dest/'steps.npy',np.array(log))
    if not pilot:
        torch.save(model.state_dict(),dest/'model.pt')
        begin=time.monotonic(),time.process_time()
        pred=infer(model,raw,ids[test])
        assert np.isfinite(pred).all()
        stats.update(infer_wall=time.monotonic()-begin[0],infer_cpu=time.process_time()-begin[1])
        np.savez_compressed(dest/'blind.npz',train=ids[train],order=ids[train[order]],validation=ids[val],test=ids[test],logits=pred)
    dump(dest/'cost.json',stats)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['pilot','production','replay'])
    p.add_argument('arm',choices=ARMS)
    a=p.parse_args()
    setup()
    raw=np.load(DATA,mmap_mode='r')
    with np.load(IDS) as z:ids,users,labels=z['ids'],z['users'],z['labels']
    if a.stage!='pilot':assert json.loads((ROOT/'pilot_admission.json').read_text())['admitted']
    for h in ([1] if a.stage=='pilot' else range(1,7)):
        fit(raw,ids,users,labels,h,a.arm,ROOT/a.stage/a.arm/f'h{h}',a.stage=='pilot')


if __name__=='__main__':
    main()
