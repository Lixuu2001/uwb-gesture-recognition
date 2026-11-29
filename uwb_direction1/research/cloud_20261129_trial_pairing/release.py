import hashlib
import json
import tarfile
import numpy as np
from sklearn.metrics import roc_auc_score
from campaign import ARCHIVE,HERE,IDS,RAW,ROOT,RESULTS,Host,clock,jedan,native,read,sha,write
from integrity import ARMS,EPS


def row_features(x,templates):
    energy=[]; times=[]; classes=[]
    for view,signal in enumerate(x):
        grid=np.array(signal,dtype=float)**2
        frame=grid.mean(1)
        energy.append(np.log(max(frame.mean(),EPS)))
        times.append([frame[i:i+5].mean() for i in range(0,90,5)])
        rms=np.array([[grid[t:t+10,r:r+21].mean()**0.5 for r in range(0,189,21)] for t in range(0,90,10)]).ravel()
        classes.append(templates[:,view]@(rms/max(np.linalg.norm(rms),EPS)))
    def centered(vec):
        z=vec-np.mean(vec)
        return z/max(np.linalg.norm(z),EPS)
    act=[]; sem=[]; align=[]; rev=[]
    for i,j in [(0,1),(0,2),(1,2)]:
        d=energy[i]-energy[j]
        act.extend([d,abs(d)])
        sem.extend([centered(classes[i])@centered(classes[j]),np.argmax(classes[i])!=np.argmax(classes[j])])
        align.append(centered(times[i])@centered(times[j]))
        rev.append(centered(times[i])@centered(times[j])[::-1])
    return np.array(act+sem+align+rev)


def audit():
    t=clock()
    pin=read(ROOT/'FREEZE.json');receipt=read(ROOT/'PRIVATE_READBACK.json')
    assert receipt['raw_readback_verified'] and receipt['owner_only'] and receipt['sha256']==sha(ARCHIVE)
    assert sha(RAW)==pin['pins']['raw'] and sha(IDS)==pin['pins']['ids']
    for name,digest in pin['code'].items():assert sha(HERE/name)==digest
    assert set(pin['files'])=={f'held{h}.npz' for h in range(1,7)}|{'pilot.json'}
    raw=np.load(RAW,mmap_mode='r');jedan.init()
    with tarfile.open(ARCHIVE) as tar,np.load(IDS) as manifest:
        assert json.load(tar.extractfile('FREEZE.json'))==pin
        assert set(tar.getnames())==set(pin['files'])|{'FREEZE.json'}
        for name,digest in pin['files'].items():
            assert sha(ROOT/name)==digest==hashlib.sha256(tar.extractfile(name).read()).hexdigest()
        for h in range(1,7):
            host=Host(h)
            with np.load(ROOT/f'held{h}.npz') as f:
                ids=f['ids']; ds=f['donors']; views=f['view']; m=manifest
                np.testing.assert_equal(ids,m['ids'][m['users']==h])
                assert set(f['val'])<=set(m['ids'][m['users']==h%6+1])
                assert set(f['train'])<=set(m['ids'][~np.isin(m['users'],[h,h%6+1])])
                order=sorted(ids,key=lambda i:hashlib.sha256(('trial-pair-v1/donor/'+str(i)).encode()).hexdigest())
                links=dict(zip(order, order[1:]+order[:1]))
                np.testing.assert_equal(ds,[links[i] for i in ids])
                np.testing.assert_equal(views,[int(hashlib.sha256(f'trial-pair-v1/view/{i}'.encode()).hexdigest(),16)%3 for i in ids])
                features=f['features']; scores=f['scores']
                for j in [0,1,31,32,len(ids)-1]:
                    x=raw[ids[j]].copy();other=x.copy();other[views[j]]=raw[ds[j],views[j]]
                    np.testing.assert_allclose([row_features(a,f['templates']) for a in [x,other]],
                                              features[:,j],atol=1e-10)
                    np.testing.assert_equal(native(host,np.stack([x,other])),[f['clean'][j],f['corrupt'][j]])
                for a,(w,b) in enumerate(zip(f['weights'],f['intercept'])):
                    val=((f['cal_features']-f['mean'])/f['scale'])@w+b
                    cut=sorted(val,reverse=True)[len(val)//50]
                    np.testing.assert_allclose(f['cuts'][a],cut)
                    actual=((features-f['mean'])/f['scale'])@w+b
                    np.testing.assert_allclose(actual,scores[a],rtol=1e-10,atol=1e-10)
                    np.testing.assert_equal(f['online'][a],actual>cut)
                    volume=int(f['online'][3].sum())
                    pairs=sorted(((j,k) for j in range(len(ids)) for k in (0,1)),key=lambda p:-scores[a,p[1],p[0]])
                    flags=np.zeros((2,len(ids)),bool)
                    for j,k in pairs[:volume]:flags[k,j]=True
                    np.testing.assert_equal(flags,f['matched'][a])
    return (clock()-t).tolist()


def ratio(events,mask):
    return float(np.mean(events[mask])) if mask.any() else None


def score(f,y,donor_y):
    clean=f['clean'];corrupt=f['corrupt'];is_known=np.isin(y,[1,4,5,7,10])
    unknown=(~is_known)&(y!=11); idle=y==11; same=y==donor_y
    stats={}
    masks={'native':np.zeros((2,len(y)),bool)}
    for mode in ('online','matched'):
        masks.update({mode+'_'+arm:z for arm,z in zip(ARMS,f[mode])})
    for name,(false_alarm,detected) in masks.items():
        out=np.where(false_alarm,-1,clean)
        stats[name]=dict(clean_alarm=float(false_alarm.mean()),recall=float(detected.mean()),
            same=ratio(detected,same),different=ratio(detected,~same),
            invalid_release=float(((corrupt>=0)&~detected).mean()),known_correct=ratio(out==y,is_known),
            known_macro=float(np.mean([np.mean(out[y==g]==g) for g in set(y[is_known])])),
            unknown_release=ratio(out>=0,unknown),idle_release=ratio(out>=0,idle))
    auc={arm:float(roc_auc_score(np.repeat([0,1],len(y)),z.ravel())) for arm,z in zip(ARMS,f['scores'])}
    return dict(support=np.bincount(y,minlength=12).tolist(),same=int(same.sum()),n=len(y),stats=stats,auc=auc,
                wall_cpu=f['total'].tolist())


def avg(values):
    usable=[v for v in values if v is not None]
    return float(np.mean(usable)) if usable else None


if __name__=='__main__':
    audited=audit()
    (ROOT/'score_once.lock').touch(exist_ok=False)
    t=clock()
    with np.load(IDS) as m:
        truth=dict(zip(m['ids'],m['labels']))
    rows=[]
    for h in range(1,7):
        with np.load(ROOT/f'held{h}.npz') as f:
            rows.append(score(f,np.array([truth[i] for i in f['ids']]),np.array([truth[i] for i in f['donors']])))
    means={a:{k:avg([r['stats'][a][k] for r in rows]) for k in metrics} for a,metrics in rows[0]['stats'].items()}
    def difference(a,b,k):
        d=[r['stats'][a][k]-r['stats'][b][k] for r in rows]
        return dict(mean=avg(d),minimum=min(d),maximum=max(d),wins=sum(v>0 for v in d),values=d)
    action=difference('native','online_timing','invalid_release')
    cost=difference('native','online_timing','known_correct')
    delta={arm:difference('matched_timing','matched_'+arm,'recall') for arm in ('combined','reversal')}
    practical=(action['mean']>=.15 and action['wins']>=4 and cost['mean']<=.02 and cost['maximum']<=.05
               and means['online_timing']['clean_alarm']<=.05)
    incremental=all(x['mean']>=.05 and x['wins']>=4 for x in delta.values())
    write(ROOT/'SUMMARY.json',dict(rows=rows,means=means,auc={a:avg([r['auc'][a] for r in rows]) for a in ARMS},
          action=action,cost=cost,delta=delta,practical=practical,incremental=incremental,
          audit_wall_cpu=audited,score_wall_cpu=(clock()-t).tolist()))
