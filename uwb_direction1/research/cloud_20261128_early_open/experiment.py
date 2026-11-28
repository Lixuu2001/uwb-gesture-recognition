"""Frozen streaming and aligned-prefix policies for the original case-2 host."""
from pathlib import Path
import importlib.util
import sys
import resource
import numpy as np
import torch
from pilot import (HOST,ROOT as TRAINED,RAW,previous,split,jedan,Inspector,anomaly_scores,
                   clock,write,read,sha,observed_clip)
HERE=Path(__file__).resolve().parent
DIR=Path('/workspace/uwb-early-open-evaluation')
IDS=previous.IDS
native_path=previous.PROJECT/'original/project/proposal_v2/pilot/early_stream.py'
spec=importlib.util.spec_from_file_location('original_stream',native_path)
native=importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)
ARMS=('deadline','fixed45','single','agree','posture')


class Draws:
    def __init__(self,rng):
        self.rng=rng
        self.values=[]

    def integers(self,*args,**kw):
        x=self.rng.integers(*args,**kw)
        self.values.append(np.asarray(x).tolist())
        return x


def streams(raw,ids,idles,leading,rng):
    draws=Draws(rng)
    data=native.build_streams(raw[ids],raw[idles],leading,draws)
    recipes=[]
    cursor=iter(draws.values)
    for i,n in enumerate(leading):
        a,b=next(cursor)
        offset=next(cursor)
        tail=135-90-n
        end=next(cursor) if tail else 0
        recipes.append([idles[a],offset,idles[b],end])
        np.testing.assert_array_equal(data[i,:,:n],raw[idles[a],:,offset:offset+n].astype('float16'))
        np.testing.assert_array_equal(data[i,:,n:n+90],raw[ids[i]].astype('float16'))
        np.testing.assert_array_equal(data[i,:,n+90:],raw[idles[b],:,end:end+tail].astype('float16'))
    assert next(cursor,None) is None
    return data.astype('float32'),recipes


class Host:
    def __init__(self,h):
        name=f'case2_held{h}'
        host=HOST/name/'host.pt'
        previous.bound(host,name+'/host.pt','cloud_20261128_inspector_transport')
        self.cfg=previous.config()
        self.base=np.array([1,4,5,7,10,11])
        self.model=previous.MultiViewOSRNet(self.cfg,6)
        state=torch.load(host,weights_only=True)
        self.model.load_state_dict(state['model'])
        self.bank={}
        for k,(w,phi,sigma) in state['bank'].items():
            head=Inspector(self.cfg.dim*2,self.cfg.inspector_hidden,self.cfg.inspector_latent,self.cfg.inspector_dropout)
            head.load_state_dict(w)
            self.bank[k]=head.eval(),phi,sigma
        self.det=jedan.Detector()
        d=TRAINED/name
        pins=read(previous.PROJECT/'results/cloud_20261128_registration_transport/AUDIT.json')['members']
        for n in ['best.pt','detector.npz','routing.npz']:
            assert sha(d/n)==pins[name+'/'+n]
        self.det.load_state_dict(torch.load(d/'best.pt',weights_only=True))
        with np.load(d/'detector.npz') as f:
            self.center,self.scale,self.cut=f['center'],f['scale'],float(f['cut'])

    def classifier(self,x):
        return previous.extract(self.model,previous.dataset(x,np.arange(len(x))),self.cfg,'cpu')[:2]

    def checkpoint(self,x):
        feat,logits=self.classifier(x)
        k=logits.argmax(1)
        native_score=-anomaly_scores(self.bank,list(range(3)),feat,k,self.cfg,'cpu')
        idx=np.arange(len(x))
        _,re,ed=jedan.extract(self.det,jedan.maps(x,idx).numpy(),idx)
        margin=jedan.combine(np.c_[native_score,-(.2*ed+.8*re)],self.center,self.scale)[:,1]-self.cut
        return logits,margin


def odds(z,k):
    other=z.astype(float).copy()
    other[np.arange(len(k)),k]=-np.inf
    return z[np.arange(len(k)),k]-np.logaddexp.reduce(other,axis=1)


def outputs(host,x):
    idx=np.arange(len(x))
    logits=[];margin=[];times=[]
    for n in [30,45,x.shape[2]]:
        start=clock()
        clip=observed_clip(x,idx,n)
        z,m=host.checkpoint(clip)
        times.append(clock()-start)
        logits.append(z);margin.append(m)
    start=clock()
    static=np.repeat(x[:,:,44:45,:],90,axis=2)
    _,sz=host.classifier(static)
    times.append(clock()-start)
    return np.stack(logits,axis=1),np.stack(margin,axis=1),sz,np.array(times)


def policies(z,m,sz,base,end):
    top=z.argmax(2)
    decision=np.where(m>=0,base[top],-1)
    decision[decision==11]=-1
    d30,d45,last=decision.T
    agree=(d45>=0)&(d30==d45)
    gain=odds(z[:,1],top[:,1])-odds(sz,top[:,1])
    early=[d45>=0,agree,agree&(gain>0)]
    pred=np.column_stack([last,d45,*[np.where(e,d45,last) for e in early]])
    frames=np.column_stack([np.full(len(z),end),np.full(len(z),45),*[np.where(e,45,end) for e in early]])
    return pred,frames,gain


def run(h,pilot=False):
    t=clock()
    ids,base,_,tr,_,te,_,_,_=split(2,h)
    with np.load(IDS) as f:
        rows=tr[f['users'][tr]==3] if pilot else te
        idle_ids=ids[rows[f['labels'][rows]==11]]
        if pilot: rows=rows[::max(1,len(rows)//24)][:24]
    query=ids[rows]
    host=Host(h);raw=np.load(RAW,mmap_mode='r')
    np.testing.assert_array_equal(host.base,base)
    with np.load(TRAINED/f'case2_held{h}/routing.npz') as f:
        np.testing.assert_array_equal(f['test'],ids[te])
        full=f['decisions'][0,:,0]
    costs={}
    for condition in ['aligned','stream']:
        synthetic=condition=='stream'
        if synthetic and not len(idle_ids): continue
        rng=np.random.default_rng(20261128+h)
        leading=rng.integers(5,46,size=len(query)) if synthetic else np.zeros(len(query),int)
        logs=[];margins=[];statics=[];recipes=[];times=np.zeros((4,2))
        for i in range(0,len(query),32):
            qi=query[i:i+32]
            if synthetic:
                x,rec=streams(raw,qi,idle_ids,leading[i:i+32],rng)
                recipes.extend(rec)
            else: x=raw[qi]
            z,m,sz,dt=outputs(host,x)
            if i==0:
                # Independent batching, and verify unobserved suffix never enters interpolation.
                for n in [30,45]:
                    altered=x[:1].copy();altered[:,:,n:]=np.nan
                    np.testing.assert_array_equal(observed_clip(x,[0],n),observed_clip(altered,[0],n))
                az,am,asz,_=outputs(host,x[:1])
                a=policies(az,am,asz,base,x.shape[2])
                b=policies(z[:1],m[:1],sz[:1],base,x.shape[2])
                for left,right in zip(a[:2],b[:2]):np.testing.assert_array_equal(left,right)
                np.testing.assert_allclose(z[:1],az,rtol=2e-5,atol=2e-5)
            times+=dt;logs.extend(z);margins.extend(m);statics.extend(sz)
        z,m,sz=map(np.asarray,[logs,margins,statics])
        end=135 if synthetic else 90
        pred,frames,gain=policies(z,m,sz,base,end)
        if not synthetic and not pilot:np.testing.assert_array_equal(pred[:,0],np.where(full==11,-1,full))
        if not pilot:
            np.savez_compressed(DIR/f'{condition}{h}.npz',ids=query,base=base,leading=leading,recipe=np.asarray(recipes),
                        logits=z,margin=m,static=sz,posture_gain=gain,pred=pred,frames=frames,times=times)
        costs[condition]=dict(n=len(query),times=times.tolist())
    costs['wall_cpu']=(clock()-t).tolist()
    write(DIR/('pilot.json' if pilot else f'cost{h}.json'),costs)


if __name__=='__main__':
    DIR.mkdir(exist_ok=True)
    jedan.init()
    if sys.argv[1]=='pilot':
        (DIR/'pilot.lock').touch(exist_ok=False)
        for p,k in [(IDS,'ids'),(RAW,'raw')]:
            assert sha(p)==read(previous.PROJECT/'results/cloud_20261128_registration_transport/PILOT.json')['inputs'][k]
        raw=np.load(RAW,mmap_mode='r')
        assert raw.shape[1:]==(3,90,189) and raw.dtype==np.float32
        run(1,True)
    else:
        h=int(sys.argv[1]);(DIR/f'held{h}.lock').touch(exist_ok=False)
        resource.setrlimit(resource.RLIMIT_CPU,(295,295))
        run(h)
