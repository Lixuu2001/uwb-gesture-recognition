"""Fit the external receiver using source data and reuse the original confirmation rule."""
import resource
import sys
import tarfile
import numpy as np
from scipy.spatial.distance import cdist
from features import HERE, ROOT, clock, read, save, sha

OLD=HERE.parent/'cloud_20261128_command_alternative'
sys.path.insert(0,str(OLD))
from alternative import calibrate,propose


def model(x,y):
    mean=x.mean(axis=0)
    scale=np.maximum(x.std(axis=0),1e-6)
    z=(x-mean)/scale
    center=z.mean(axis=0)
    features=z-center
    outputs=np.eye(7)[y]
    offset=outputs.mean(axis=0)
    targets=outputs-offset
    weights=np.linalg.solve(features.T@features+np.eye(features.shape[1]),features.T@targets)
    centroids=np.stack([z[y==k].mean(axis=0) for k in range(7)])
    return dict(mean=mean,scale=scale,center=center,offset=offset,weights=weights,centroids=centroids)


def infer(x,fit):
    z=(x-fit['mean'])/fit['scale']
    logits=(z-fit['center'])@fit['weights']+fit['offset']
    ranked=np.argsort(-logits,axis=1,kind='stable')
    row=np.arange(len(z))
    gap=logits[row,ranked[:,0]]-logits[row,ranked[:,1]]
    distance=cdist(z,fit['centroids'],'sqeuclidean')/z.shape[1]
    return z,logits,ranked,gap,distance


def fold(x,train,ty,val,query,query_ids,pilot=False):
    t=clock()
    fit=model(x[train],ty)
    vz,vl,vr,vg,vd=infer(x[val],fit)
    tr=(x[train]-fit['mean'])/fit['scale']
    # An independent dual ridge solution checks the actual score scale used for rejection.
    a=tr-fit['center']
    dual=np.linalg.solve(a@a.T+np.eye(len(tr)),np.eye(7)[ty]-fit['offset'])
    verify=(vz-fit['center'])@a.T@dual+fit['offset']
    np.testing.assert_allclose(verify,vl,atol=1e-9,rtol=1e-9)
    threshold=np.quantile(vg,.10)
    accepted=vg>=threshold
    prompt_cut=calibrate(vr[accepted,0],vd[accepted],np.arange(7))
    checked=propose(vr[accepted,0],vd[accepted],np.arange(7),prompt_cut)
    assert (checked>=0).sum()<=accepted.sum()//10
    if pilot:
        return dict(training=len(train),validation=len(val),accepted=int(accepted.sum()),
                    prompts=int((checked>=0).sum()),wall_cpu=(clock()-t).tolist())
    z,logits,rank,gap,dist=infer(x[query],fit)
    active=gap>=threshold
    native=np.where(active,rank[:,0],-1)
    candidate=np.full(len(z),-1,dtype=int)
    candidate[active]=propose(native[active],dist[active],np.arange(7),prompt_cut)
    prompted=candidate>=0
    individual=cdist(z,tr,'sqeuclidean')
    individual[ty[None,:]==native[:,None]]=np.inf
    exemplar=ty[individual.argmin(axis=1)]
    # Equal-count offline uncertainty queue. No intent or gesture identity enters this order.
    issued=np.flatnonzero(active)
    order=issued[np.lexsort((query_ids[issued],gap[issued]))]
    uncertain=np.zeros(len(z),bool)
    uncertain[order[:int(prompted.sum())]]=True
    assert uncertain.sum()==prompted.sum() and np.all(candidate[prompted]!=native[prompted])
    return dict(**fit,train=train,ty=ty,val=val,query=query,threshold=threshold,prompt_cut=prompt_cut,
                native=native,runner=rank[:,1],candidate=candidate,exemplar=exemplar,uncertain=uncertain,
                logits=logits,dist=dist,gap=gap)


def campaign(mode):
    resource.setrlimit(resource.RLIMIT_CPU,(900,900))
    t=clock()
    source=read('source.json')
    assert sha(ROOT/'features.npy')==source['feature_sha256'] and sha(ROOT/'index.json')==source['manifest_sha256']
    x=np.load(ROOT/'features.npy')
    rows=read('index.json')
    groups=np.array([r['group'] for r in rows]);names=np.array([r['gesture'] for r in rows])
    groups_all,classes=np.unique(groups),np.unique(names)
    ids=np.array([r['id'] for r in rows])
    assert len(set(ids))==1260 and len(classes)==14
    files=[]
    for h,held in enumerate(groups_all):
        valid=groups_all[(h+1)%6]
        src=(groups!=held)&(groups!=valid)
        for role in range(2):
            known=classes[role::2]
            train=np.flatnonzero(src & np.isin(names,known))
            val=np.flatnonzero((groups==valid)&np.isin(names,known))
            query=np.flatnonzero(groups==held)
            assert len(train)==420 and len(val)==105 and len(query)==210
            ty=np.searchsorted(known,names[train])
            result=fold(x,train,ty,val,query,ids[query],pilot=mode=='pilot')
            if mode=='pilot':
                save('pilot.json',result)
                return
            out=ROOT/f'group{h}_vocab{role}.npz'
            result.update(known=known,group=held,query_ids=ids[query])
            if mode=='prepare':
                with out.open('xb') as fp:np.savez_compressed(fp,**result)
            else:
                assert mode=='replay'
                with np.load(out) as prior:
                    for k,v in result.items():np.testing.assert_array_equal(prior[k],v)
            files.append(out)
    save(mode+'.json',dict(wall_cpu=(clock()-t).tolist(),cells=len(files)))
    if mode=='replay':
        files.extend(ROOT/n for n in ('index.json','features.npy','source.json','pilot.json','prepare.json','replay.json'))
        save('FREEZE.json',dict(files={p.name:sha(p) for p in files},
            code={n:sha(HERE/n) for n in ('PROTOCOL.md','features.py','transfer.py','release.py')},
            original_rule_sha256=sha(OLD/'alternative.py')))
        with tarfile.open(ROOT/'external_confirmation_v1.tgz','x:gz') as tar:
            for p in files+[ROOT/'FREEZE.json']:tar.add(p,arcname=p.name)


if __name__=='__main__':campaign(sys.argv[1])
