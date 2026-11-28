"""Train the matching detector and attach a five-shot bank to each archived host."""
import importlib.util
import math
import resource
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'cloud_20261128_registration_route'))
import route as previous
from config import REG_TEST_CASES
from uwb_osr.registration import _register_method_b, proto_dist_matrix, conformal_q_vector
from uwb_osr.data import MVDataset

spec = importlib.util.spec_from_file_location('jedan_x4', HERE.parent/'cloud_20261128_jedan_transfer/experiment.py')
jedan = importlib.util.module_from_spec(spec)
spec.loader.exec_module(jedan)
ROOT = Path('/workspace/uwb-registration-transport')
HOST = Path('/workspace/uwb-inspector-transport')
MAP = jedan.ROOT/'maps.npy'
IDS, RAW = previous.IDS, previous.RAW
sha, read, write, clock = previous.sha, previous.read, previous.write, previous.clock


def split(case,h):
    original = REG_TEST_CASES[case]
    base = np.asarray(original['base'])
    new = np.array([original['register'], original['unknown']])
    assert len(set(np.r_[base,new.ravel()])) == 12 and np.all(np.diff(base)>0)
    with np.load(IDS) as f:
        ids,people = f['ids'],f['users']
        assert len(set(ids)) == len(ids) == 6900 and set(people)==set(range(1,7))
        tr = np.flatnonzero(~np.isin(people,[h,h%6+1]))
        ca = np.flatnonzero(people==h%6+1)
        yt,yv = f['labels'][tr],f['labels'][ca]
        support = []
        for c in new.ravel():
            rows = tr[yt==c]
            picks = previous._balanced_shots(rows,people[rows],5,np.random.RandomState(20261128+100*h+c))
            assert len(set(picks))==5
            support.append(picks)
        kt,kv = np.isin(yt,base),np.isin(yv,base)
        te = np.flatnonzero(people==h)
        all_rows = np.r_[tr[kt],ca[kv],te,np.ravel(support)]
        assert len(set(all_rows))==len(all_rows)
        return ids,base,new,tr[kt],ca[kv],te,np.array(support),np.searchsorted(base,yt[kt]),np.searchsorted(base,yv[kv])


def pilot():
    ROOT.mkdir(exist_ok=True)
    pinned=read(previous.PROJECT/'results/cloud_20261128_jedan_transfer/PRIVATE_READBACK.json')['members']
    assert sha(jedan.ROOT/'input.json')==pinned['input.json']
    inputs=read(jedan.ROOT/'input.json')
    for path,key in [(IDS,'ids'),(RAW,'raw'),(MAP,'maps')]:
        assert sha(path)==inputs[key]
    for case in range(2,6):
        for h in range(1,7):
            d=HOST/f'case{case}_held{h}'
            for name in ['host.pt','production.npz']:
                previous.bound(d/name,str((d/name).relative_to(HOST)),'cloud_20261128_inspector_transport')
    jedan.init()
    _,_,_,tr,_,_,_,yt,_=split(2,1)
    arr=np.load(MAP,mmap_mode='r')
    net=jedan.Detector()
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    times=[]
    for batch in np.array_split(np.arange(192),6):
        t=clock()
        loss=jedan.train_step(net,opt,torch.from_numpy(arr[tr[batch]]),torch.from_numpy(yt[batch]))
        assert np.isfinite(loss)
        times.append((clock()-t).tolist())
    write(ROOT/'pilot.json',dict(times=times,inputs=inputs,verified_hosts=24))


def fit(out,arr,tr,ca,yt,yv):
    net=jedan.Detector()
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    xt,xv=torch.from_numpy(arr[tr]),torch.from_numpy(arr[ca])
    yt,yv=torch.from_numpy(yt),torch.from_numpy(yv)
    best=float('inf')
    hist=[]
    for ep in range(1,54):
        total=0.
        for batch in torch.randperm(len(xt)).split(32):
            total+=len(batch)*jedan.train_step(net,opt,xt[batch],yt[batch])
        val=jedan.loss(*jedan.outputs(net,xv),yv).item()
        assert math.isfinite(total) and math.isfinite(val)
        hist.append([ep,total/len(xt),val])
        if val<best:
            best,best_ep=val,ep
            torch.save(net.state_dict(),out/'best.tmp')
            (out/'best.tmp').replace(out/'best.pt')
        write(out/'history.json',dict(epochs=hist,best=best_ep))
        if ep-best_ep>=10: break


def detector_output(out,arr,ca,te,host):
    model=jedan.Detector()
    model.load_state_dict(torch.load(out/'best.pt',weights_only=True))
    d,re,ed=jedan.extract(model,arr,np.r_[ca,te])
    side=-(.2*ed+.8*re)
    center,scale,lim=jedan.fit_calibration(host[:len(ca)],side[:len(ca)])
    scores=jedan.combine(np.c_[host,side],center,scale)[:,1]
    np.testing.assert_allclose(lim[1],np.sort(scores[:len(ca)])[len(ca)-math.ceil(.95*len(ca))])
    return dict(d=d,re=re,scores=scores,cut=lim[1],center=center,scale=scale)


def cell(case,h):
    resource.setrlimit(resource.RLIMIT_CPU,(400,400))
    start=clock()
    assert (ROOT/'pilot.json').exists()
    name=f'case{case}_held{h}'
    out=ROOT/name
    out.mkdir(exist_ok=False)
    ids,base,new,tr,ca,te,shots,yt,yv=split(case,h)
    source=HOST/name
    with np.load(source/'production.npz') as f:
        for key,val in [('known',base),('train',ids[tr]),('calibration',ids[ca]),('test',ids[te])]:
            np.testing.assert_array_equal(f[key],val)
        host=np.r_[f['cal_host'],f['scores'][:,0]]
        pred=f['pred']
    arr=np.load(MAP,mmap_mode='r')
    jedan.init()
    fit(out,arr,tr,ca,yt,yv)
    fitted=clock()
    det=detector_output(out,arr,ca,te,host)
    for key,arr2 in detector_output(out,arr,ca,te,host).items():
        np.testing.assert_array_equal(det[key],arr2)
    np.savez_compressed(out/'detector.npz',**det)
    accepted=np.where(det['scores'][len(ca):]>=det['cut'],pred,-1)
    cfg=previous.config()
    model=previous.MultiViewOSRNet(cfg,6)
    model.load_state_dict(torch.load(source/'host.pt',weights_only=True)['model'])
    raw=np.load(RAW,mmap_mode='r')
    target=np.full(len(raw),-1)
    target[ids[tr]]=yt
    target[ids[shots.ravel()]]=np.repeat(np.arange(6,12),5)
    def ds(rows):
        return MVDataset(raw,target,ids[rows],normalize='abs_std')
    bank,views=_register_method_b(model,ds(tr),ds(shots.ravel()),cfg,'cpu',6)
    features,logits,_=previous.extract(model,ds(np.r_[ca,te]),cfg,'cpu')
    np.testing.assert_array_equal(base[logits[len(ca):].argmax(1)],pred)
    d=proto_dist_matrix(bank,list(range(12)),features,views,'cpu')
    centers=np.stack([[bank[c,v][1].numpy() for v in range(views)] for c in range(12)])
    spreads=np.array([[bank[c,v][2] for v in range(views)] for c in range(12)])
    alt=np.column_stack([np.linalg.norm(features.numpy()-p,axis=2).mean(1)/(s.mean()+1e-6)
                         for p,s in zip(centers,spreads)])
    np.testing.assert_allclose(d,alt,rtol=2e-5,atol=2e-5)
    q=conformal_q_vector(dict(n_base=6,n_reg=3,R_cal=d[:len(ca),:6],y_cal=yv),.05,'global')[0]
    altq=np.sort(alt[np.arange(len(ca)),yv])[min(len(ca),math.ceil(.95*(len(ca)+1)))-1]
    np.testing.assert_allclose(q,altq,rtol=2e-5)
    decisions=[]
    for i,reg in enumerate(new):
        def decode(matrix,cut):
            cols=np.r_[0:6,6+3*i:9+3*i]
            x=matrix[len(ca):,cols]
            novel=previous.nearest(x[:,6:],reg,cut)
            old=previous.nearest(x[:,:6],base,cut)
            joint=previous.nearest(x,np.r_[base,reg],cut)
            return np.column_stack([accepted,joint,np.where(accepted>=0,accepted,novel),
                                    np.where(novel>=0,novel,accepted),np.where(old>=0,old,novel)])
        result=decode(d,q)
        np.testing.assert_array_equal(result,decode(alt,altq))
        decisions.append(result)
    np.savez_compressed(out/'routing.npz',classes=base,novel=new,train=ids[tr],validation=ids[ca],
                        test=ids[te],support=ids[shots],dist=d[len(ca):],cal_dist=d[:len(ca),:6],
                        centers=centers,spreads=spreads,q=q,decisions=decisions)
    write(out/'cost.json',dict(fit=(fitted-start).tolist(),total=(clock()-start).tolist()))


if __name__=='__main__':
    if sys.argv[1]=='pilot': pilot()
    else: cell(*map(int,sys.argv[1:]))
