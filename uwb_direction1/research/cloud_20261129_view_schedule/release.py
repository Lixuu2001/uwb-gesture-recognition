"""Independent reconstruction precedes one joint held-person scoring pass."""
import hashlib
import json
import tarfile
import numpy as np
from campaign import ARCHIVE,ARMS,HERE,IDS,RAW,RESULTS,ROOT,TRAINED,Host,clock,forward,jedan,ordered,read,sha,write


def replay(raw,i,plan=None):
    frames=np.zeros((3,90,189),'f4')
    requested=[]
    prior_times=[[] for _ in range(3)]
    speeds=[None]*3
    last=np.zeros((3,189),'f4')
    for t in range(90):
        if plan is not None:v=int(plan[t])
        elif t<6:v=t%3
        else:
            gaps=[t-hist[-1] for hist in prior_times]
            mean=sum(speeds)/3
            priority=gaps if max(gaps)>=6 else [age*(.5+1.5*s/(mean+1e-12)) for age,s in zip(gaps,speeds)]
            v=priority.index(max(priority))
        value=raw[i,v,t]
        if prior_times[v]:
            secant=np.sqrt(np.mean((value.astype(float)-last[v])**2))/(t-prior_times[v][-1])
            speeds[v]=secant if speeds[v] is None else (secant+speeds[v])/2
        last[v]=value
        prior_times[v].append(t)
        requested.append(v)
        frames[:,t]=last
    return frames,np.array(requested)


def audit():
    start=clock()
    pin=read(ROOT/'FREEZE.json');receipt=read(ROOT/'PRIVATE_READBACK.json')
    assert receipt['raw_readback_verified'] and receipt['sha256']==sha(ARCHIVE)
    assert sha(IDS)==pin['inputs']['ids'] and sha(RAW)==pin['inputs']['raw']
    for n,d in pin['code'].items():assert sha(HERE/n)==d
    with tarfile.open(ARCHIVE) as tar:
        assert set(tar.getnames())==set(pin['members'])|{'FREEZE.json'}
        assert json.load(tar.extractfile('FREEZE.json'))==pin
        for n,d in pin['members'].items():
            assert sha(ROOT/n)==d==hashlib.sha256(tar.extractfile(n).read()).hexdigest()
    raw=np.load(RAW,mmap_mode='r');jedan.init()
    with np.load(IDS) as m,np.load(ROOT/'source.npz') as src:
        for i,tr in zip(src['ids'],src['trace']):
            np.testing.assert_equal(replay(raw,i)[1],tr)
        for h in range(1,7):
            host=Host(h)
            path=TRAINED/f'case2_held{h}'/'routing.npz'
            pins=read(RESULTS/'cloud_20261128_registration_transport/AUDIT.json')['members']
            assert sha(path)==pins[f'case2_held{h}/routing.npz']
            with np.load(path) as native,np.load(ROOT/f'held{h}.npz') as f:
                ids=f['ids'];trace=f['trace'];actions=f['actions'];fixed=int(f['fixed'])
                np.testing.assert_equal(ids,ordered(m['ids'][m['users']==h],h))
                np.testing.assert_equal(f['train'],native['train'])
                np.testing.assert_equal(f['val'],ordered(native['validation'],h%6+1)[:96])
                np.testing.assert_equal(fixed,(f['cal'][:,1:]==f['cal'][:,[0]]).sum(0).argmax())
                expected=dict(zip(native['test'],native['decisions'][0,:,0]))
                np.testing.assert_equal(actions[:,0],[expected[i] if expected[i]!=11 else -1 for i in ids])
                assert trace.shape==(len(ids),90) and np.isin(trace,[0,1,2]).all()
                for j in sorted(set([0,1,31,32,len(ids)-1])):
                    i=ids[j]; donor=ids[j-1] if j else int(f['first'])
                    _,prev=replay(raw,donor)
                    candidate,actual=replay(raw,i)
                    np.testing.assert_equal(actual,trace[j])
                    x=np.stack([raw[i],replay(raw,i,[fixed]*90)[0],replay(raw,i,np.arange(90)%3)[0],
                                candidate,replay(raw,i,prev)[0]])
                    np.testing.assert_equal(forward(host,x),actions[j])
    return (clock()-start).tolist()


def rate(mask,event):
    return float(event[mask].mean()) if mask.any() else None


def score(f,y):
    active=np.array([1,4,5,7,10]);known=np.isin(y,active);idle=y==11;unknown=~(known|idle)
    actions=f['actions'];ref=actions[:,0];good=known&(ref==y)
    stats={}
    for j,arm in enumerate(ARMS):
        out=actions[:,j]
        stats[arm]=dict(agreement=float((out==ref).mean()),known=rate(known,out==y),
            macro=float(np.mean([np.mean(out[y==k]==k) for k in active if np.any(y==k)])),
            lost=rate(good,out!=y),unknown=rate(unknown,out>=0),new_unknown=rate(unknown,(ref<0)&(out>=0)),
            idle=rate(idle,out>=0),accuracy=float(np.mean(out==np.where(known,y,-1))))
    tr=f['trace']
    return dict(clips=len(y),fixed=int(f['fixed']),support=np.bincount(y,minlength=12).tolist(),clean_good=int(good.sum()),
        stats=stats,reads=np.bincount(tr.ravel(),minlength=3).tolist(),switch=float(np.mean(tr[:,1:]!=tr[:,:-1])),
        stages=f['stages'].tolist(),wall_cpu=f['wall_cpu'].tolist())


if __name__=='__main__':
    audit_cost=audit()
    (ROOT/'score_once.lock').touch(exist_ok=False)
    t=clock()
    with np.load(IDS) as m:
        truth=dict(zip(m['ids'],m['labels']))
    persons=[]
    for h in range(1,7):
        with np.load(ROOT/f'held{h}.npz') as f:
            persons.append(score(f,np.array([truth[i] for i in f['ids']])))
    def vector(arm,k):
        return np.array([p['stats'][arm][k] for p in persons if p['stats'][arm][k] is not None])
    means={a:{k:float(vector(a,k).mean()) for k in persons[0]['stats'][a]} for a in ARMS}
    paired={}
    for a in ARMS:
        paired[a]={}
        for k in means[a]:
            diff=vector('adaptive',k)-vector(a,k)
            paired[a][k]=dict(mean=float(diff.mean()),min=float(diff.min()),max=float(diff.max()),wins=int((diff>0).sum()))
    practical=bool(means['adaptive']['agreement']>=.90 and vector('adaptive','agreement').min()>=.85 and
                   paired['full']['known']['mean']>=-.03 and paired['full']['unknown']['mean']<=.02)
    increment=all(paired[a]['agreement']['mean']>=.01 and paired[a]['agreement']['wins']>=4 and
                  paired[a]['new_unknown']['mean']<=.01 for a in ('cyclic','donor'))
    write(ROOT/'SUMMARY.json',dict(persons=persons,means=means,paired=paired,practical=practical,
        incremental=increment,audit_wall_cpu=audit_cost,score_wall_cpu=(clock()-t).tolist()))
