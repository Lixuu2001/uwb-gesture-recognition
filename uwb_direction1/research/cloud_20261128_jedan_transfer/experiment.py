"""Case-disjoint inputs and trained UWB transfer of Janjua et al., Eqs. 13–19."""
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cloud_20261128_attached_distance'))
from run_native import IDS, RAW, KNOWN, PROJECT
from gate import fit_calibration, combine
import hashlib

ROOT=Path('/workspace/uwb-jedan-transfer')
HOST=Path('/workspace/uwb-inspector-full-source')
PIN=json.loads((PROJECT/'results/cloud_20261128_full_source_inspector/PRIVATE_READBACK.json').read_text())
SEED=20261128


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def save(path,doc):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')
    temp.replace(path)


def read(path):
    return json.loads(path.read_text())


def init():
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)


def split(h):
    with np.load(IDS) as f:
        ids,people,y=(f[k] for k in ('ids','users','labels'))
    np.testing.assert_array_equal(np.unique(people),np.arange(1,7))
    assert len(np.unique(ids))==len(ids)==6900
    val=h%6+1
    tr=np.flatnonzero(np.isin(people,[u for u in range(1,7) if u not in (h,val)]) & np.isin(y,KNOWN))
    ca=np.flatnonzero((people==val)&np.isin(y,KNOWN))
    te=np.flatnonzero(people==h)
    return ids,tr,ca,te,torch.from_numpy(np.searchsorted(KNOWN,y[tr])),torch.from_numpy(np.searchsorted(KNOWN,y[ca]))


def maps(raw,ids):
    x=torch.from_numpy(raw[ids].copy())
    sq=(x-x.mean(2,keepdim=True)).square()
    return F.adaptive_avg_pool2d(sq,(16,24)).sqrt()/sq.mean((2,3),keepdim=True).sqrt().clamp_min(1e-12)


def block(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.BatchNorm2d(b),nn.LeakyReLU(.01))


class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        enc=[block(3,16)]
        for a,b in [(16,32),(32,64),(64,128)]:
            enc.extend((block(a,b),nn.MaxPool2d(2)))
        self.encoder=nn.Sequential(*enc,nn.Flatten(),nn.Linear(128*2*3,128))
        decoder=[nn.Linear(128,128*2*3),nn.Unflatten(1,(128,2,3))]
        for a,b in [(128,64),(64,32),(32,16)]:
            decoder.extend((nn.ConvTranspose2d(a,b,2,stride=2),block(b,b)))
        self.decoder=nn.Sequential(*decoder,nn.Conv2d(16,3,3,padding=1))
        self.centers=nn.Parameter(torch.randn(len(KNOWN),128)*.1)

    def forward(self,x):
        z=self.encoder(x)
        d=torch.linalg.vector_norm(z[:,None]-self.centers[None],dim=-1)
        re=(self.decoder(z)-x).square().mean((1,2,3))
        return d,re


def loss(d,re,y):
    other=~F.one_hot(y,len(KNOWN)).bool()
    return (re+d.gather(1,y[:,None]).flatten()+
            (other/d.clamp_min(1e-6)).sum(1)).mean()


def train_step(net,opt,x,y):
    net.train()
    obj=loss(*net(x),y)
    opt.zero_grad()
    obj.backward()
    opt.step()
    return obj.item()


@torch.no_grad()
def outputs(net,x):
    net.eval()
    chunks=[net(b) for b in x.split(32)]
    return tuple(torch.cat(arr) for arr in zip(*chunks))


def prepare():
    if (ROOT/'PILOT.json').exists(): raise FileExistsError('pilot')
    init()
    assert digest(RAW)=='3004e7a2aa44cb4ffd763a6ef3bf30c85d2b7dc0499140c195c48fa3ed6ce519'
    assert digest(IDS)=='d932f8910326ebf9c114c36e90026e5bf1cf8fdc71233816c9b389dabe3bdc50'
    ids,tr,_,_,y,_=split(1)
    raw=np.load(RAW,mmap_mode='r')
    x=maps(raw,ids[tr[:288]])
    net=Detector()
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    train_step(net,opt,x[:32],y[:32])
    times=[]; ev=[]
    for i in range(1,9):
        sl=slice(i*32,(i+1)*32)
        t=time.process_time()
        train_step(net,opt,x[sl],y[sl])
        times.append(time.process_time()-t)
    for i in range(3):
        t=time.process_time()
        d,re=outputs(net,x[i*32:(i+1)*32])
        loss(d,re,y[i*32:(i+1)*32]).item()
        ev.append(time.process_time()-t)
    ntrain=nval=0
    for h in range(1,7):
        _,tr,ca,_,_,_=split(h)
        ntrain+=math.ceil(len(tr)/32)
        nval+=math.ceil(len(ca)/32)
    total=float(np.median(times)*ntrain+np.median(ev)*nval)
    limit=min(500, math.floor(1620/(1.8*total)))
    save(ROOT/'PILOT.json',dict(train_seconds=times,eval_seconds=ev,six_fold_epoch_cpu_estimate=total,
                               epochs=limit,parameters=sum(p.numel() for p in net.parameters())))
    print('epoch ceiling',limit,'projected CPU per six-fold epoch',total,flush=True)
    if limit<3: return
    cache=np.lib.format.open_memmap(ROOT/'maps.npy',mode='w+',dtype='float32',shape=(len(ids),3,16,24))
    for i in range(0,len(ids),40):
        cache[i:i+40]=maps(raw,ids[i:i+40]).numpy()
    cache.flush()
    save(ROOT/'input.json',dict(maps=digest(ROOT/'maps.npy'),ids=digest(IDS),raw=digest(RAW)))


def extract(net,arr,rows):
    d,re=outputs(net,torch.from_numpy(arr[rows]))
    ed=(F.softmax(-d/.7,dim=1)*d).sum(1)
    return d.numpy(),re.numpy(),ed.numpy()


def run(h):
    init()
    start=time.monotonic(),time.process_time()
    ids,tr,ca,te,yt,yv=split(h)
    assert np.all(np.diff(KNOWN)>0)
    out=ROOT/f'held{h}'
    out.mkdir(exist_ok=False)
    ref=HOST/'production'/f'held{h}.npz'
    assert digest(ref)==PIN['members'][f'production/held{h}.npz']
    assert digest(ROOT/'maps.npy')==read(ROOT/'input.json')['maps']
    with np.load(ref) as f:
        for key,rows in [('train',tr),('calibration',ca),('test',te)]:
            np.testing.assert_array_equal(f[key],ids[rows])
        host=np.r_[f['cal_host'],f['scores'][:,0]]
        pred=f['pred']
        old=f['scores']
        cuts=f['thresholds']
    arr=np.load(ROOT/'maps.npy',mmap_mode='r')
    xt,xv=torch.from_numpy(arr[tr]),torch.from_numpy(arr[ca])
    net=Detector()
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    best=float('inf'); hist=[]; best_ep=0
    ceiling=read(ROOT/'PILOT.json')['epochs']
    assert ceiling>=3
    for ep in range(1,ceiling+1):
        running=0.
        for batch in torch.randperm(len(xt)).split(32):
            running+=train_step(net,opt,xt[batch],yt[batch])*len(batch)
        val=loss(*outputs(net,xv),yv).item()
        assert math.isfinite(val) and math.isfinite(running)
        hist.append([ep,running/len(xt),val])
        if val<best:
            best,best_ep=val,ep
            torch.save(net.state_dict(),out/'best.tmp')
            (out/'best.tmp').replace(out/'best.pt')
        save(out/'history.json',dict(epochs=hist,best=best_ep))
        if ep-best_ep>=10: break
    fit=time.monotonic()-start[0],time.process_time()-start[1]
    for phase in ('production','replay'):
        net=Detector()
        net.load_state_dict(torch.load(out/'best.pt',weights_only=True))
        d,re,ed=extract(net,arr,np.r_[ca,te])
        side=-(.2*ed+.8*re)
        center,scale,lim=fit_calibration(host[:len(ca)],side[:len(ca)])
        fusion=combine(np.c_[host,side],center,scale)[:,1]
        new=np.c_[fusion,side,-ed,-re]
        cut=np.sort(new[:len(ca)],axis=0)[len(ca)-math.ceil(.95*len(ca))]
        np.testing.assert_allclose(cut[0],lim[1])
        np.savez_compressed(out/f'{phase}.npz',train=ids[tr],validation=ids[ca],test=ids[te],pred=pred,
                d=d,re=re,cal_host=host[:len(ca)],scores=np.c_[old,new[len(ca):]],
                cuts=np.r_[cuts,cut],median=center,scale=scale)
    assert digest(out/'production.npz')==digest(out/'replay.npz')
    save(out/'time.json',dict(fit=fit,total=[time.monotonic()-start[0],time.process_time()-start[1]]))


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    if sys.argv[1]=='pilot': prepare()
    else: run(int(sys.argv[1]))
