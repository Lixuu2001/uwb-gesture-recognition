from pathlib import Path
import resource
import sys
import tarfile
import numpy as np
from sklearn.linear_model import LogisticRegression
from integrity import COLS, EPS, descriptors, donor_indices, flag, paired, unit

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cloud_20261128_command_review'))
from review import Host, RAW, IDS, TRAINED, previous, jedan, clock, read, sha, write
ROOT=Path('/workspace/uwb-trial-pairing')
ARCHIVE=ROOT/'trial_pairing_v1.tgz'
RESULTS=previous.PROJECT/'results'


def native(host,x):
    logits,margin=host.checkpoint(x)
    names=host.base[logits.argmax(1)]
    return np.where((margin>=0)&(names!=11),names,-1)


def extract(raw,ids):
    parts=[descriptors(raw[ids[i:i+24]]) for i in range(0,len(ids),24)]
    return tuple(np.concatenate(group) for group in zip(*parts))


def fit(source,validation,held):
    xs=source.reshape(-1,source.shape[-1])
    mean=xs.mean(0); scale=np.maximum(xs.std(0),EPS)
    std=(xs-mean)/scale
    y=np.repeat([0,1],source.shape[1])
    weights=[]; intercept=[]; cuts=[]; scores=[]
    for cols in COLS:
        model=LogisticRegression(C=1,max_iter=500,solver='lbfgs').fit(std[:,cols],y)
        assert model.n_iter_[0]<500
        w=np.zeros(len(mean)); w[cols]=model.coef_[0]
        b=model.intercept_[0]
        val=((validation[0]-mean)/scale)@w+b
        cuts.append(np.sort(val)[-(len(val)//50+1)])
        scores.append(((held-mean)/scale)@w+b)
        weights.append(w);intercept.append(b)
    return dict(mean=mean,scale=scale,weights=weights,intercept=intercept,cuts=np.array(cuts),scores=np.array(scores))


def run():
    ROOT.mkdir(exist_ok=True,mode=0o700)
    (ROOT/'prepare.lock').touch(exist_ok=False)
    resource.setrlimit(resource.RLIMIT_CPU,(900,900))
    jedan.init()
    pin=read(RESULTS/'cloud_20261128_command_review/FREEZE.json')['inputs']
    reg=read(RESULTS/'cloud_20261128_registration_transport/AUDIT.json')['members']
    assert sha(RAW)==pin['raw'] and sha(IDS)==pin['ids']
    raw=np.load(RAW,mmap_mode='r')
    start=clock()
    with np.load(IDS) as m:
        ids,people=m['ids'],m['users']
        assert len(set(ids))==len(ids)==6900 and set(people)==set(range(1,7)) and np.all(np.diff(ids)>0)
        pilot_ids=np.array(read(RESULTS/'cloud_20261128_command_review/SOURCE_PILOT.json')['ids'])
        assert set(pilot_ids)<=set(ids[people==3])
        t=clock(); sample=extract(raw,pilot_ids)
        d,v=donor_indices(pilot_ids,np.full(len(pilot_ids),3))
        src_labels=dict(zip(ids[people==3],m['labels'][people==3]))
        y=np.array([src_labels[i] for i in pilot_ids])
        templates=unit(np.stack([sample[2][y==k].mean(0) for k in np.unique(y)]))
        z=paired(sample,templates,d,v)
        assert np.isfinite(z).all()
        write(ROOT/'pilot.json',dict(ids=pilot_ids.tolist(),person=3,wall_cpu=(clock()-t).tolist()))
        t=clock(); all_desc=extract(raw,ids); feature_cost=(clock()-t).tolist()
        for h in range(1,7):
            tick=clock()
            name=f'case2_held{h}/routing.npz'
            assert sha(TRAINED/name)==reg[name]
            with np.load(TRAINED/name) as f:
                tr,va,te=[f[k] for k in ('train','validation','test')]
                who=~np.isin(people,[h,h%6+1])
                assert set(tr)<=set(ids[who]) and set(va)<=set(ids[people==h%6+1])
                np.testing.assert_equal(te,ids[people==h])
                lookup=dict(zip(ids[who],m['labels'][who]))
                yt=np.array([lookup[i] for i in tr])
                base=f['classes']
                assert set(yt)==set(base)
                templates=unit(np.stack([all_desc[2][np.searchsorted(ids,tr[yt==k])].mean(0) for k in base]))
                clean=f['decisions'][0,:,0];clean=np.where(clean==11,-1,clean)
            matrices=[]
            for subset in (tr,va,te):
                idx=np.searchsorted(ids,subset)
                donor,view=donor_indices(subset,people[idx])
                matrices.append(paired(tuple(x[idx] for x in all_desc),templates,donor,view))
            fitted=fit(*matrices)
            online,ranked=flag(fitted['scores'],fitted['cuts'])
            model=Host(h);corrupt=[]
            for i in range(0,len(te),32):
                span=np.arange(i,min(i+32,len(te)))
                x=raw[te[span]].copy()
                x[np.arange(len(span)),view[span]]=raw[te[donor[span]],view[span]]
                corrupt.extend(native(model,x))
            np.savez_compressed(ROOT/f'held{h}.npz',train=tr,val=va,ids=te,templates=templates,
                    cal_features=matrices[1][0],features=matrices[2],donors=te[donor],view=view,
                    clean=clean,corrupt=corrupt,online=online,matched=ranked,**fitted,total=clock()-tick)
            print('Frozen',h,flush=True)
    files=sorted(ROOT.glob('held*.npz'))+[ROOT/'pilot.json']
    assert len(files)==7
    write(ROOT/'FREEZE.json',dict(files={p.name:sha(p) for p in files},pins=pin,features_wall_cpu=feature_cost,
          wall_cpu=(clock()-start).tolist(),code={s:sha(HERE/s) for s in ('PROTOCOL.md','integrity.py','campaign.py')}))
    with tarfile.open(ARCHIVE,'x:gz') as tar:
        for p in files+[ROOT/'FREEZE.json']:tar.add(p,arcname=p.name)


if __name__=='__main__':run()
