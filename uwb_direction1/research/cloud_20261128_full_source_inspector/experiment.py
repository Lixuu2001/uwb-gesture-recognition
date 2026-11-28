"""Cost and paired full-source development experiment with the original MV-OSR host."""
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'cloud_20261128_attached_distance'))
from run_native import (ROOT as OLD, PROJECT, IDS, FEATURES, KNOWN, RAW, Config,
                        MVDataset, MultiViewOSRNet, Inspector, inspector_output, train_inspectors)
from uwb_osr.inspector import extract
from gate import DistanceGate

ROOT = Path('/workspace/uwb-inspector-full-source')
SEED = 20261128
CAP = 7200
PIN = json.loads((PROJECT/'results/cloud_20261128_attached_distance/PRIVATE_READBACK.json').read_text())
def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1<<20), b''):
            digest.update(block)
    return digest.hexdigest()


def clock():
    return np.array([time.monotonic(), time.process_time()])


def seed():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)


def write(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def config():
    return Config(seed=SEED, device='cpu', inspector_epochs=12, batch_size_insp=64,
                  n_pos_syn=64, n_neg_syn=64)


def source(h):
    path=OLD/f'inspector_h{h}.pt'
    assert sha(path)==PIN['members'][path.name]
    return torch.load(path, map_location='cpu', weights_only=True)['model']


def split(h):
    with np.load(IDS) as f:
        ids, users, y = f['ids'], f['users'], f['labels']
    valid = h%6+1
    tr = np.flatnonzero(~np.isin(users,[h,valid]) & np.isin(y,KNOWN))
    ca = np.flatnonzero((users==valid) & np.isin(y,KNOWN))
    te = np.flatnonzero(users==h)
    return ids,tr,ca,te,y[tr]


def dataset(raw, indices, labels=None):
    target=np.zeros(len(raw), dtype=np.int64)
    if labels is not None:
        mapping={k:i for i,k in enumerate(KNOWN)}
        target[indices]=[mapping[k] for k in labels]
    return MVDataset(raw,target,indices,normalize='abs_std')


def step(model, optim, x, y):
    optim.zero_grad()
    loss=F.cross_entropy(model(x)['logits'], y)
    loss.backward()
    optim.step()
    return float(loss.detach())


def run_pilot(raw):
    started=clock()
    ids,tr,_,_,labels=split(1)
    ds=dataset(raw,ids[tr],labels)
    counts=[len(split(h)[1]) for h in range(1,7)]
    results={}
    for pool in ('flatten','mean'):
        seed()
        cfg=config()
        cfg.pool=pool
        model=MultiViewOSRNet(cfg,len(KNOWN))
        if pool=='mean':
            model.load_state_dict(source(1))
        opt=torch.optim.Adam(model.parameters(),lr=cfg.lr,weight_decay=cfg.weight_decay)
        it=iter(DataLoader(ds,batch_size=16,shuffle=True))
        duration=[]
        for _ in range(3):
            t=clock()
            x,y=next(it)
            step(model,opt,x,y)
            duration.append(clock()-t)
        model.eval()
        with torch.no_grad():
            x,y=next(iter(DataLoader(ds,batch_size=256,shuffle=True)))
            feat=model(x)['f_views'][:,0].contiguous()
        stage_params=sum(v.numel() for v in model.parameters())
        del opt,model
        gc.collect()
        head=Inspector(feat.shape[1],1024,128)
        optimizer=torch.optim.Adam(head.parameters(),lr=cfg.lr)
        size=256 if pool=='flatten' else 64
        durations=[]
        for _ in range(3):
            t=clock()
            with torch.no_grad():
                head.eval()
                phi=head(feat[y==0]).mean(0)
            head.train()
            p=torch.exp(-(head(feat[:size])-phi).norm(dim=1)).clamp(1e-6,1-1e-6)
            z=(y[:size]!=0).float()
            loss=-((1-z)*p.log()+z*(1-p).log()).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            durations.append(clock()-t)
        paper=pool=='flatten'
        n1=sum(math.ceil(n/16) for n in counts)*(150 if paper else 1)
        n2=sum(math.ceil((n+(7000 if paper else 128))/size) for n in counts)*18*(40 if paper else 12)
        typical=np.median(duration,axis=0)*n1+np.median(durations,axis=0)*n2
        # Allow for source feature extraction, replay, auditing and checkpoint I/O.
        estimate=typical*1.25+np.array([360,720])
        results[pool]=dict(stage1_step=np.array(duration).tolist(),inspector_step=np.array(durations).tolist(),
              stage1_updates=n1,inspector_updates=n2,stage1_parameters=stage_params,
              inspector_parameters=sum(v.numel() for v in head.parameters()),
              training_projection=typical.tolist(),allowance_projection=estimate.tolist(),
              six_host_weights_bytes=6*4*(stage_params+18*sum(v.numel() for v in head.parameters())))
        del head,optimizer,feat
        gc.collect()
    results.update(measured=(clock()-started).tolist(),cap_seconds=CAP,fold_training_counts=counts)
    write(ROOT/'PILOT.json',results)
    print(json.dumps(results),flush=True)


def native(h,mode,raw,descriptor,ids_ref):
    start=clock()
    seed()
    cfg=config()
    ids,tr,ca,te,labels=split(h)
    np.testing.assert_array_equal(ids_ref,ids)
    path=ROOT/f'host{h}.pt'
    model=MultiViewOSRNet(cfg,len(KNOWN))
    ds=dataset(raw,ids[tr],labels)
    if mode=='production':
        assert not path.exists()
        model.load_state_dict(source(h))
        model.train()
        opt=torch.optim.Adam(model.parameters(),lr=cfg.lr,weight_decay=cfg.weight_decay)
        losses=[]
        for x,y in DataLoader(ds,batch_size=16,shuffle=True,drop_last=False):
            losses.append(step(model,opt,x,y))
        assert len(losses)==math.ceil(len(ds)/16) and np.isfinite(losses).all()
        after_stage1=clock()
        bank,_=train_inspectors(model,ds,cfg,len(KNOWN),'cpu',verbose=False)
        after_stage2=clock()
        tmp=path.with_suffix('.tmp')
        torch.save(dict(model=model.state_dict(),bank={k:(n.state_dict(),p,s) for k,(n,p,s) in bank.items()}),tmp)
        tmp.replace(path)
        write(ROOT/f'train{h}.json',dict(losses=losses,source_checkpoint_sha=PIN['members'][f'inspector_h{h}.pt'],
                       stage1=(after_stage1-start).tolist(),stage2=(after_stage2-after_stage1).tolist()))
    else:
        state=torch.load(path,map_location='cpu',weights_only=True)
        model.load_state_dict(state['model'])
        bank={}
        for k,(weights,phi,sigma) in state['bank'].items():
            head=Inspector(cfg.dim*2, cfg.inspector_hidden, cfg.inspector_latent)
            head.load_state_dict(weights)
            bank[k]=(head.eval(),phi,sigma)
    query=np.r_[ca,te]
    pred,conf=inspector_output(model,bank,dataset(raw,ids[query]),cfg)
    if mode=='production':
        gate=DistanceGate(descriptor[tr]).calibrate(conf[:len(ca)],descriptor[ca])
        gate.save(ROOT/f'gate{h}.npz')
    else:
        gate=DistanceGate.load(ROOT/f'gate{h}.npz')
    decision,scores=gate.decide(pred[len(ca):],conf[len(ca):],descriptor[te])
    dest=ROOT/mode
    dest.mkdir(exist_ok=True)
    np.savez_compressed(dest/f'held{h}.npz',train=ids[tr],calibration=ids[ca],test=ids[te],
                  pred=pred[len(ca):], scores=scores, thresholds=gate.thresholds, decision=decision,
                  cal_host=conf[:len(ca)])
    write(ROOT/f'{mode}_time{h}.json',(clock()-start).tolist())
    print(mode,h,(clock()-start).round(2).tolist(),flush=True)


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    mode=sys.argv[1]
    assert sha(RAW)=='3004e7a2aa44cb4ffd763a6ef3bf30c85d2b7dc0499140c195c48fa3ed6ce519'
    assert sha(IDS)=='d932f8910326ebf9c114c36e90026e5bf1cf8fdc71233816c9b389dabe3bdc50'
    raw=np.load(RAW,mmap_mode='r')
    if mode=='pilot':
        assert not (ROOT/'PILOT.json').exists()
        run_pilot(raw)
    elif mode in ('production','replay'):
        pilot=json.loads((ROOT/'PILOT.json').read_text())
        assert max(pilot['flatten']['training_projection'])>CAP
        assert max(pilot['mean']['allowance_projection'])<CAP
        assert sha(FEATURES)=='e6e9f60823c657928a7f663fa1c425b424dc667eb9257bd1dbc1c69c606a7432'
        with np.load(FEATURES) as z:
            ids_ref=z['ids']
            descriptor=z['center'].reshape(len(ids_ref),126)
        for held in range(1,7):
            native(held,mode,raw,descriptor,ids_ref)
    else:
        raise ValueError(mode)
