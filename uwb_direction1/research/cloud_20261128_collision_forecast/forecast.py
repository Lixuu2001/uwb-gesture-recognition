"""Forecast a proposed gesture's probability of interception by the base recognizer."""
import resource
import sys
from pathlib import Path
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cloud_20261128_enrollment_feedback'))
from feedback import (previous, jedan, Inspector, anomaly_scores, HOST, ROOT as TRAINED, IDS, RAW,
                      MAP, read, write, sha, clock, split)
ROOT=Path('/workspace/uwb-collision-forecast')
ARMS=('raw_count','smoothed_count','unshifted','shifted','constant')


def shift_table(medians):
    delta=medians[None,:,:]-medians[:,None,:]
    for i in range(len(medians)):
        delta[i,i]=np.nan
    return delta,max(.001,float(np.nanmedian(abs(delta))))


def sigmoid(x):
    return np.exp(-np.logaddexp(0,-x))


def forecast(margins, owners, medians):
    delta,temp=shift_table(medians)
    scores=[]
    for m,people in zip(margins,owners):
        original=[]
        shifted=[]
        for s in np.unique(people):
            x=m[people==s]
            original.append(sigmoid(x/temp).mean())
            target=[]
            for offsets in delta[s]:
                valid=offsets[np.isfinite(offsets)]
                if len(valid):
                    target.append(sigmoid((x[:,None]+valid)/temp).mean())
            assert len(target)==3
            shifted.append(np.mean(target))
        k=np.count_nonzero(m>=0)
        scores.append([k/5,(k+1)/7,np.mean(original),np.mean(shifted),.5])
    return np.asarray(scores),temp


def margin_inputs(case,h):
    ids,base,new,tr,_,_,shots,yt,_=split(case,h)
    with np.load(IDS) as f:
        people=f['users']
    source=np.unique(people[tr])
    ref=[]
    for person in source:
        for c in range(len(base)):
            group=tr[(people[tr]==person)&(yt==c)][:16]
            if len(group)>=8:
                ref.extend(group)
    ref=np.asarray(ref)
    rows=np.r_[ref,shots.ravel()]
    assert len(np.unique(rows))==len(rows) and set(people[rows])==set(range(1,7))-{h,h%6+1}
    return ids,base,new.ravel(),source,ref,shots,people,np.searchsorted(tr,ref),yt


def produce(case,h):
    resource.setrlimit(resource.RLIMIT_CPU,(70,70))
    start=clock()
    name=f'case{case}_held{h}'
    out=ROOT/name
    out.mkdir(exist_ok=False)
    ids,base,novel,source,ref,shots,people,trpos,yt=margin_inputs(case,h)
    rows=np.r_[ref,shots.ravel()]
    prior=TRAINED/name
    host=HOST/name/'host.pt'
    previous.bound(host,name+'/host.pt','cloud_20261128_inspector_transport')
    pins=read(previous.PROJECT/'results/cloud_20261128_registration_transport/AUDIT.json')['members']
    for n in ['routing.npz','best.pt','detector.npz']:
        assert sha(prior/n)==pins[name+'/'+n]
    with np.load(prior/'routing.npz') as f:
        np.testing.assert_array_equal(f['support'],ids[shots])
        np.testing.assert_array_equal(f['train'][trpos],ids[ref])
    cfg=previous.config()
    model=previous.MultiViewOSRNet(cfg,6)
    state=torch.load(host,weights_only=True)
    model.load_state_dict(state['model'])
    bank={}
    for k,(weights,phi,sigma) in state['bank'].items():
        head=Inspector(cfg.dim*2,cfg.inspector_hidden,cfg.inspector_latent,cfg.inspector_dropout)
        head.load_state_dict(weights)
        bank[k]=head.eval(),phi,sigma
    ds=previous.dataset(np.load(RAW,mmap_mode='r'),ids[rows])
    feat,logits,_=previous.extract(model,ds,cfg,'cpu')
    native=-anomaly_scores(bank,list(range(3)),feat,logits.argmax(1),cfg,'cpu')
    det=jedan.Detector()
    det.load_state_dict(torch.load(prior/'best.pt',weights_only=True))
    _,re,ed=jedan.extract(det,np.load(MAP,mmap_mode='r'),rows)
    with np.load(prior/'detector.npz') as f:
        signals=np.c_[native,-(.2*ed+.8*re)]
        margin=jedan.combine(signals,f['center'],f['scale'])[:,1]-f['cut']
        np.testing.assert_allclose(margin,((signals-f['center'])/f['scale']).sum(1)-f['cut'])
    ref_user=np.searchsorted(source,people[ref])
    ref_class=yt[trpos]
    medians=np.full((4,6),np.nan)
    for s in range(4):
        for c in range(6):
            take=(ref_user==s)&(ref_class==c)
            if take.any():
                medians[s,c]=np.median(margin[:len(ref)][take])
    m=margin[len(ref):].reshape(6,5)
    users=np.searchsorted(source,people[shots])
    prob,temp=forecast(m,users,medians)
    assert np.isfinite(prob).all() and np.logical_and(prob>=0,prob<=1).all()
    np.savez_compressed(out/'forecast.npz',base=base,novel=novel,source=source,reference=ids[ref],
                        ref_user=ref_user,ref_class=ref_class,ref_margin=margin[:len(ref)],medians=medians,
                        support=ids[shots],owners=users,margin=m,prob=prob,temperature=temp)
    write(out/'cost.json',dict(wall_cpu=(clock()-start).tolist(),reference=len(ref),support=30,
                               host=sha(host),detector=pins[name+'/best.pt'],bindings=pins[name+'/routing.npz']))


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    jedan.init()
    if sys.argv[1]=='pilot':
        for p,key in [(IDS,'ids'),(RAW,'raw'),(MAP,'maps')]:
            assert sha(p)==read(previous.PROJECT/'results/cloud_20261128_registration_transport/PILOT.json')['inputs'][key]
        produce(2,1)
        cost=read(ROOT/'case2_held1/cost.json')
        assert max(cost['wall_cpu'])*24<1800
        print(cost['wall_cpu'])
    else:
        produce(int(sys.argv[1]),int(sys.argv[2]))
