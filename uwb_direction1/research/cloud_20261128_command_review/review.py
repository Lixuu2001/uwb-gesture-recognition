"""Retrospective audit queues on pinned, already-issued commands."""
from pathlib import Path
import hashlib
import resource
import sys
import tarfile
import numpy as np
import torch
from scipy.stats import rankdata

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cloud_20261128_early_open'))
from prefix_worker import Host,HOST,TRAINED,IDS,RAW,previous,jedan,sha,clock,read,write

ROOT=Path('/workspace/uwb-command-review')
ARCHIVE=ROOT/'uwb_command_review_24_queues_v1.tgz'
ARMS=('random_draw','margin','softmax','centroid','deepgini','two','three')


def queues(case,h,ids,base,logits,margin,d):
    assert all(np.isfinite(a).all() for a in (logits,margin,d))
    k=logits.argmax(1)
    accepted=(margin>=0)&(base[k]!=11)
    rows=np.flatnonzero(accepted)
    z=logits[rows].astype('d')
    prob=np.exp(z-z.max(1,keepdims=True))
    prob/=prob.sum(1,keepdims=True)
    distance=d[rows].astype('d')
    index=np.arange(len(rows))
    assigned=distance[index,k[rows]].copy()
    distance[index,k[rows]]=np.inf
    scores=np.stack([-margin[rows],1-prob.max(1),assigned-distance.min(1),1-(prob**2).sum(1)])
    a,b,c=(rankdata(s) for s in scores[:3])
    ties=np.array([hashlib.sha256(f'20261128/{case}/{h}/{i}'.encode()).hexdigest() for i in ids[rows]])
    priorities=np.vstack([np.zeros(len(rows)),scores,a+b,a+b+c])
    order=np.stack([np.lexsort((ties,-s)) for s in priorities])
    assert len(rows)>0 and all(np.array_equal(np.sort(r),index) for r in order)
    return dict(ids=ids[rows],pred=base[k[rows]],score=scores,order=order,base=base,
                logits=z,margin=margin[rows],dist=d[rows],total=len(ids))


def pilot(raw):
    with np.load(IDS) as f:
        source=f['users']==3
        ids=f['ids'][source];y=f['labels'][source]
    pilot_ids=np.concatenate([ids[y==k][:8] for k in range(12)])
    start=clock()
    host=Host(1)
    x=raw[pilot_ids]
    z,m=host.checkpoint(x)
    d,_,_=jedan.extract(host.det,jedan.maps(x,np.arange(len(x))).numpy(),np.arange(len(x)))
    q=queues(2,1,pilot_ids,host.base,z,m,d)
    return dict(n=len(x),source_person=3,queue=len(q['ids']),budget=max(1,len(q['ids'])//10),
                ids=pilot_ids.tolist(),wall_cpu=(clock()-start).tolist())


def cell(case,h,raw,ids,people):
    start=clock()
    name=f'case{case}_held{h}'
    production=HOST/name/'production.npz'
    previous.bound(production,name+'/production.npz','cloud_20261128_inspector_transport')
    pins=read(previous.PROJECT/'results/cloud_20261128_registration_transport/AUDIT.json')['members']
    for filename in ('routing.npz','detector.npz'):
        assert sha(TRAINED/name/filename)==pins[name+'/'+filename]
    with np.load(production) as p,np.load(TRAINED/name/'routing.npz') as r,np.load(TRAINED/name/'detector.npz') as de:
        test=p['test'];cal=p['calibration'];base=p['known'];expected=p['pred']
        for a,b in [(test,ids[people==h]),(test,r['test']),(base,r['classes']),(cal,r['validation']),(p['train'],r['train'])]:
            np.testing.assert_array_equal(a,b)
        assert set(cal)<=set(ids[people==h%6+1]) and set(p['train'])<=set(ids[~np.isin(people,[h,h%6+1])])
        margin=de['scores'][len(cal):]-float(de['cut'])
        d=de['d'][len(cal):]
        native=r['decisions'][0,:,0]
    if case==2:
        path=Path('/workspace/uwb-early-open-evaluation')/f'aligned{h}.npz'
        assert sha(path)==read(previous.PROJECT/'results/cloud_20261128_early_open/AUDIT.json')['members'][path.name]
        with np.load(path) as f:
            np.testing.assert_array_equal(f['ids'],test)
            z=f['logits'][:,2]
    else:
        path=HOST/name/'host.pt'
        previous.bound(path,name+'/host.pt','cloud_20261128_inspector_transport')
        cfg=previous.config()
        model=previous.MultiViewOSRNet(cfg,len(base))
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['model'])
        _,z,_=previous.extract(model,previous.dataset(raw,test),cfg,'cpu')
    np.testing.assert_array_equal(base[z.argmax(1)],expected)
    np.testing.assert_array_equal(native,np.where(margin>=0,expected,-1))
    q=queues(case,h,test,base,z,margin,d)
    np.testing.assert_array_equal(q['ids'],test[(native>=0)&(native!=11)])
    dst=ROOT/(name+'.npz')
    np.savez_compressed(dst,**q)
    return dst,dict(case=case,person=h,queue=len(q['ids']),wall_cpu=(clock()-start).tolist())


def main(mode):
    ROOT.mkdir(exist_ok=True)
    (ROOT/f'{mode}.lock').touch(exist_ok=False)
    resource.setrlimit(resource.RLIMIT_CPU,(1200,1200))
    tick=clock()
    pins=read(previous.PROJECT/'results/cloud_20261128_registration_transport/PILOT.json')['inputs']
    assert sha(IDS)==pins['ids'] and sha(RAW)==pins['raw']
    with np.load(IDS) as f:
        ids,people=f['ids'],f['users']
    assert set(people)==set(range(1,7)) and len(ids)==len(set(ids))==6900
    raw=np.load(RAW,mmap_mode='r')
    jedan.init()
    if mode=='pilot':
        write(ROOT/'pilot.json',pilot(raw))
        return
    assert mode=='prepare' and read(ROOT/'pilot.json')['budget']>0
    files=[ROOT/'pilot.json'];cost=[]
    for case in range(2,6):
        for h in range(1,7):
            path,c=cell(case,h,raw,ids,people)
            files.append(path);cost.append(c)
    elapsed=(clock()-tick).tolist()
    assert max(elapsed)<1200
    write(ROOT/'freeze.json',dict(cost=cost,wall_cpu=elapsed,inputs=pins,code=sha(Path(__file__)),
        protocol=sha(HERE/'PROTOCOL.md'),files={f.name:sha(f) for f in files}))
    with tarfile.open(ARCHIVE,'x:gz') as tar:
        for f in files+[ROOT/'freeze.json']:tar.add(f,arcname=f.name)


if __name__=='__main__':main(sys.argv[1])
