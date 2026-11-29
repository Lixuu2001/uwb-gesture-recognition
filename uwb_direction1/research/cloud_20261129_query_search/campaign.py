import hashlib
import resource
import sys
import tarfile
from pathlib import Path
import numpy as np
import torch
from retrieval import components,scores,thresholds

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cloud_20261128_command_review'))
from review import IDS,RAW,HOST,TRAINED,clock,jedan,previous,read,sha,write
ROOT=Path('/workspace/uwb-query-search')
ARCHIVE=ROOT/'query_search_v1.tgz'
RESULTS=previous.PROJECT/'results'
DISC=Path('/workspace/uwb-unknown-discovery')
FAMILY=Path('/workspace/uwb-family-feedback')


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def cell(c,h,raw,m,pilot=False):
    t=clock()
    key=f'case{c}_held{h}'
    hist=DISC/(key+'.npz');fam=FAMILY/hist.name;bank=TRAINED/key/'routing.npz'
    for path,study in [(fam,'family_feedback'),(hist,'unknown_discovery')]:
        assert sha(path)==read(RESULTS/f'cloud_20261129_{study}/FREEZE.json')['files'][path.name]
    assert sha(bank)==read(RESULTS/'cloud_20261128_registration_transport/AUDIT.json')['members'][key+'/routing.npz']
    with np.load(hist) as prev,np.load(fam) as f,np.load(bank) as b:
        train,validation,pool,base=(prev[k] for k in ('train','validation','pool','base'))
        for a,other in [(train,b['train']),(validation,b['validation']),(base,b['classes']),
                        (pool,f['ids'][f['native']<0]),(b['test'],prev['total_ids'])]:
            np.testing.assert_equal(a,other)
        ids,users=m['ids'],m['users'];sid=~np.isin(users,[h,h%6+1])
        assert set(pool)<=set(ids[users==h]) and set(validation)<=set(ids[users==h%6+1]) and set(train)<=set(ids[sid])
        ysrc=dict(zip(ids[sid],m['labels'][sid]))
        usrc=dict(zip(ids[sid],users[sid]))
        target=b['novel'].ravel(); keep=target!=11
        target=target[keep]; query=b['support'][keep].ravel(); query_y=np.repeat(target,5)
        assert set(target)==set(range(11))-set(base) and len(set(query))==len(query)
        assert all(ysrc[i]==k for i,k in zip(query,query_y))
        refs=[]
        for u in sorted(set(usrc.values())):
            for k in base:
                rows=[i for i in train if usrc[i]==u and ysrc[i]==k]
                refs.extend(sorted(rows,key=lambda i:hashlib.sha256(f'query-reference-v1/{i}'.encode()).digest())[:4])
        refs=np.array(refs)
        assert len(set(refs))==len(refs)>=10 and set(refs).isdisjoint(query)
        val=validation[f['vs']]
        assert set(m['labels'][users==h%6+1][np.isin(ids[users==h%6+1],val)])<=set(base)
        cfg=previous.config();ck=HOST/key/'host.pt'
        previous.bound(ck,key+'/host.pt','cloud_20261128_inspector_transport')
        net=previous.MultiViewOSRNet(cfg,len(base))
        net.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True)['model'])
        def encode(rows):
            return previous.extract(net,previous.dataset(raw,rows),cfg,'cpu')[0].numpy()
        tmp=encode(np.r_[query,refs,val])
        q,r,v=np.split(tmp,[len(query),len(query)+len(refs)])
        vc=components(q,r,v);vs=scores(*vc);cuts=thresholds(vs)
        if pilot:
            write(ROOT/'pilot.json',dict(query_n=len(q),bg_n=len(r),validation_n=len(v),source_val_wall_cpu=(clock()-t).tolist()))
        g=encode(pool)
        assert digest(g)==prev['feature_digest'].item() and np.all(np.diff(pool)>0)
        start=clock();parts=components(q,r,g);sc=scores(*parts)
        assert np.isfinite(sc).all() and len(pool)>=8
        order=np.argsort(-sc,axis=-1,kind='stable').astype('i2')
        return dict(train=train,validation=validation,val_pool=val,base=base,query=query,query_y=query_y,
            refs=refs,pool=pool,cosines=parts[0],view_bias=parts[1],pooled_bias=parts[2],val_scores=vs,
            cuts=cuts,order=order,selection_cost=(clock()-start),total=(clock()-t))


if __name__=='__main__':
    ROOT.mkdir(mode=0o700,exist_ok=True)
    (ROOT/'prepare.lock').touch(exist_ok=False)
    resource.setrlimit(resource.RLIMIT_CPU,(900,900));jedan.init()
    pin=read(RESULTS/'cloud_20261129_unknown_discovery/FREEZE.json')['pins']
    assert sha(RAW)==pin['raw'] and sha(IDS)==pin['ids']
    raw=np.load(RAW,mmap_mode='r');t=clock()
    with np.load(IDS) as m:
        assert set(m['users'])==set(range(1,7)) and len(set(m['ids']))==len(m['ids'])==6900
        for c in range(2,6):
            for h in range(1,7):
                np.savez_compressed(ROOT/f'case{c}_held{h}.npz',**cell(c,h,raw,m,c==2 and h==1))
            print('Frozen vocabulary',c,flush=True)
    files=sorted(ROOT.glob('case*.npz'))+[ROOT/'pilot.json']
    assert len(files)==25
    write(ROOT/'FREEZE.json',dict(files={p.name:sha(p) for p in files},pins=pin,
        wall_cpu=(clock()-t).tolist(),code={s:sha(HERE/s) for s in ['PROTOCOL.md','campaign.py','retrieval.py']}))
    with tarfile.open(ARCHIVE,'x:gz') as tar:
        for p in files+[ROOT/'FREEZE.json']:tar.add(p,arcname=p.name)
