"""Audit forecasts, seal the source-only archive, then join previously frozen query decisions."""
import hashlib
import math
import sys
import tarfile
import numpy as np
from forecast import ARMS, HERE, ROOT, TRAINED, IDS, previous, margin_inputs, read, write, sha

ARCHIVE=ROOT/'uwb_registration_collision_forecasts_v1.tgz'
POLICIES=(*ARMS,'always_warn','never_warn')


def audit(case,h,path):
    ids,base,new,people,ref,shots,users,idx,yt=margin_inputs(case,h)
    with np.load(path) as f:
        for k,value in [('reference',ids[ref]),('support',ids[shots]),('source',people),('base',base),
                        ('novel',new),('ref_class',yt[idx]),('owners',np.searchsorted(people,users[shots])),
                        ('ref_user',np.searchsorted(people,users[ref]))]:
            np.testing.assert_array_equal(f[k],value)
        med={}
        for u,c,x in zip(f['ref_user'],f['ref_class'],f['ref_margin']):
            med.setdefault((u,c),[]).append(x)
        assert all(8<=len(v)<=16 for v in med.values())
        med={k:np.median(v) for k,v in med.items()}
        offsets={(s,t):[med[t,c]-med[s,c] for c in range(6) if (t,c) in med and (s,c) in med]
                 for s in range(4) for t in range(4) if s!=t}
        temp=max(.001,np.median([abs(d) for v in offsets.values() for d in v]))
        np.testing.assert_allclose(temp,f['temperature'])
        def logistic(m):
            return 1/(1+math.exp(-max(-700,min(700,m/temp))))
        for j,(m,owners) in enumerate(zip(f['margin'],f['owners'])):
            simple=shifted=0.
            for x,s in zip(m,owners):
                weight=1/(len(set(owners))*sum(owners==s))
                simple+=weight*logistic(x)
                for t in set(range(4))-{s}:
                    ds=offsets[s,t]
                    shifted+=weight*sum(logistic(x+d) for d in ds)/(3*len(ds))
            count=sum(m>=0)
            np.testing.assert_allclose(f['prob'][j],(count/5,(count+1)/7,simple,shifted,.5),atol=1e-12)
        if (case,h)==(2,1):
            pilot=read(previous.PROJECT/'results/cloud_20261128_enrollment_feedback/SOURCE_PILOT.json')
            assert all(sum(m>=0)==pilot['proposals'][str(c)]['accepted_as_base'] for m,c in zip(f['margin'][:3],new[:3]))


def seal():
    files=[ROOT/'campaign.json']
    cpu=0.
    for c in range(2,6):
        for h in range(1,7):
            d=ROOT/f'case{c}_held{h}'
            path=d/'forecast.npz'
            audit(c,h,path)
            files.extend([path,d/'cost.json'])
            cpu+=read(d/'cost.json')['wall_cpu'][1]
    assert cpu<1800
    write(ROOT/'audit.json',dict(cells=24,proposals=144,cpu_seconds=cpu,
          members={str(p.relative_to(ROOT)):sha(p) for p in files},
          code={n:sha(HERE/n) for n in ['PROTOCOL.md','evaluate.py','forecast.py']}))
    with tarfile.open(ARCHIVE,'x:gz') as tar:
        for p in [*files,ROOT/'audit.json']:
            tar.add(p,arcname=str(p.relative_to(ROOT)))


def aggregate(rows):
    cells={(r['case'],r['held']) for r in rows}
    return {key:{metric:float(np.mean([np.mean([r['metrics'][key][metric] for r in rows
                                     if (r['case'],r['held'])==cell]) for cell in sorted(cells)]))
                  for metric in rows[0]['metrics'][key]} for key in POLICIES}


def score():
    receipt=read(ROOT/'PRIVATE_READBACK.json')
    assert receipt['raw_readback_verified'] and receipt['owner_only'] and receipt['sha256']==sha(ARCHIVE)
    members={**read(ROOT/'audit.json')['members'],'audit.json':sha(ROOT/'audit.json')}
    with tarfile.open(ARCHIVE) as tar:
        assert set(tar.getnames())==set(members)
        for name,digest in members.items():
            assert sha(ROOT/name)==digest==hashlib.file_digest(tar.extractfile(name),'sha256').hexdigest()
    pins=read(previous.PROJECT/'results/cloud_20261128_registration_transport/AUDIT.json')['members']
    assert sha(IDS)==read(previous.PROJECT/'results/cloud_20261128_registration_transport/PILOT.json')['inputs']['ids']
    for c in range(2,6):
        for h in range(1,7):
            n=f'case{c}_held{h}/routing.npz'
            assert sha(TRAINED/n)==pins[n]
    (ROOT/'score_once.lock').touch(exist_ok=False)
    with np.load(IDS) as f:
        truth=dict(zip(f['ids'],f['labels']))
        people=dict(zip(f['ids'],f['users']))
    rows=[];missing=[]
    for c in range(2,6):
        for h in range(1,7):
            name=f'case{c}_held{h}'
            with np.load(ROOT/name/'forecast.npz') as p, np.load(TRAINED/name/'routing.npz') as held:
                ids=held['test']
                assert set(people[j] for j in ids)=={h}
                labels=np.array([truth[j] for j in ids])
                base=held['decisions'][0,:,0]
                np.testing.assert_array_equal(base,held['decisions'][1,:,0])
                for gesture,probs in zip(p['novel'],p['prob']):
                    g=labels==gesture
                    if not g.any():
                        missing.append([c,h,int(gesture)])
                        continue
                    k=int(np.count_nonzero(base[g]>=0));n=int(g.sum());y=k/n
                    actual=2*k>=n
                    row=dict(case=c,held=h,gesture=int(gesture),clips=n,intercepted=k,target=y,
                             high=actual,metrics={},forecast=dict(zip(ARMS,probs)))
                    for key,prob in zip(POLICIES,[*probs,1.,0.]):
                        warn=prob>=.5
                        metrics=dict(warning_loss=float(warn!=actual),miss=float(actual and not warn),
                                     unnecessary=float(warn and not actual))
                        if key in ARMS:
                            metrics.update(mse=(prob-y)**2,mae=abs(prob-y))
                        row['metrics'][key]=metrics
                    rows.append(row)
    assert len(rows)+len(missing)==144
    means=aggregate(rows)
    users=[aggregate([r for r in rows if r['held']==h]) for h in range(1,7)]
    cases=[aggregate([r for r in rows if r['case']==c]) for c in range(2,6)]
    confusion={}
    for key in POLICIES:
        fn=sum(int(r['metrics'][key]['miss']) for r in rows)
        fp=sum(int(r['metrics'][key]['unnecessary']) for r in rows)
        high=sum(r['high'] for r in rows)
        tp=high-fn;tn=len(rows)-high-fp
        confusion[key]=dict(tp=tp,tn=tn,fp=fp,fn=fn,
                            recall=tp/high if high else None,precision=tp/(tp+fp) if tp+fp else None)
    def gain(m): return m['raw_count']['mse']-m['shifted']['mse']
    checks=dict(magnitude=gain(means)>=.01,over_unshifted=means['shifted']['mse']<means['unshifted']['mse'],
                over_smoothed=means['shifted']['mse']<means['smoothed_count']['mse'],
                people=sum(gain(m)>0 for m in users)>=4,cases=sum(gain(m)>0 for m in cases)>=3,
                warnings=means['shifted']['warning_loss']<=means['raw_count']['warning_loss'])
    write(ROOT/'SUMMARY.json',dict(means=means,people=users,cases=cases,rows=rows,missing=missing,
                                   confusion=confusion,checks=checks,passed=all(checks.values())))


if __name__=='__main__':
    {'seal':seal,'score':score}[sys.argv[1]]()
