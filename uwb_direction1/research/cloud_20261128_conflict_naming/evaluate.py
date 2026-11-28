"""Freeze source forecasts and score the held confusion identities exactly once."""
import hashlib
import sys
import tarfile
import numpy as np
from names import ARMS, HERE, ROOT, IDS, TRAINED, previous, read, write, sha

ARCHIVE = ROOT/'uwb_enrollment_conflict_names_v1.tar.gz'


def seal():
    paths=[ROOT/'costs.json',ROOT/'pilot.json']
    for c in range(2,6):
        for h in range(1,7):
            path=ROOT/f'case{c}_held{h}.npz'
            with np.load(path) as f:
                pred=f['names']
                assert pred.shape==(6,len(ARMS)) and np.isin(pred,np.r_[f['base'],-1]).all()
                assert (pred[f['accepted'].sum(1)<3]==-1).all()
                for stable,plain in [(2,1),(4,3)]:
                    assert np.all((pred[:,stable]==-1)|(pred[:,stable]==pred[:,plain]))
            paths.append(path)
    audit=dict(members={p.name:sha(p) for p in paths},source={p:sha(HERE/p) for p in
               ['PROTOCOL.md','names.py','evaluate.py']})
    write(ROOT/'audit.json',audit)
    with tarfile.open(ARCHIVE,'x:gz') as tar:
        for p in paths+[ROOT/'audit.json']:
            tar.add(p,arcname=p.name)


def measures(rows):
    res={}
    for arm in ARMS:
        answers=[r['decision'][arm] for r in rows]
        called=sum(x>=0 for x in answers)
        correct=sum(x>=0 and x==r['target'] for x,r in zip(answers,rows))
        wrong=called-correct
        no_target=sum(x>=0 and r['target']<0 for x,r in zip(answers,rows))
        n=len(rows)
        res[arm]=dict(n=n,correct=correct,wrong=wrong,wrong_id=wrong-no_target,no_target_errors=no_target,
                      silent=n-called,missed_targets=sum(r['target']>=0 for r in rows)-correct,
                      precision=correct/called if called else None,coverage=called/n,yield_correct=correct/n,
                      wrong_rate=wrong/n,utility=(correct-2*wrong)/n,unit_cost_utility=(correct-wrong)/n)
    return res


def average(rows):
    cells=sorted({(r['case'],r['held']) for r in rows})
    results=[measures([r for r in rows if (r['case'],r['held'])==cell]) for cell in cells]
    return {arm:{k:sum(m[arm][k] for m in results)/len(results)
                 for k in ('yield_correct','wrong_rate','coverage','utility','unit_cost_utility')} for arm in ARMS}


def score():
    receipt=read(ROOT/'PRIVATE_READBACK.json')
    assert receipt['raw_readback_verified'] and receipt['owner_only'] and sha(ARCHIVE)==receipt['sha256']
    members={**read(ROOT/'audit.json')['members'],'audit.json':sha(ROOT/'audit.json')}
    with tarfile.open(ARCHIVE) as tar:
        assert set(tar.getnames())==set(members)
        for name,digest in members.items():
            assert sha(ROOT/name)==digest==hashlib.file_digest(tar.extractfile(name),'sha256').hexdigest()
    pins=read(previous.PROJECT/'results/cloud_20261128_registration_transport/AUDIT.json')['members']
    for c in range(2,6):
        for h in range(1,7):
            key=f'case{c}_held{h}/routing.npz'
            assert sha(TRAINED/key)==pins[key]
    assert sha(IDS)==read(ROOT/'costs.json')['inputs']['ids']
    (ROOT/'score_once.lock').touch(exist_ok=False)
    with np.load(IDS) as f:
        labels=dict(zip(f['ids'],f['labels']))
        people=dict(zip(f['ids'],f['users']))
    rows=[];missing=[]
    for c in range(2,6):
        for h in range(1,7):
            name=f'case{c}_held{h}'
            with np.load(ROOT/(name+'.npz')) as pred,np.load(TRAINED/name/'routing.npz') as frozen:
                base=pred['base']
                np.testing.assert_array_equal(base,frozen['classes'])
                ids=frozen['test']
                assert all(people[i]==h for i in ids)
                y=np.asarray([labels[i] for i in ids])
                old=frozen['decisions'][0,:,0]
                np.testing.assert_array_equal(old,frozen['decisions'][1,:,0])
                for new,out in zip(pred['novel'],pred['names']):
                    take=(y==new);n=int(take.sum())
                    if n==0:
                        missing.append([c,h,int(new)])
                        continue
                    counts=np.asarray([(old[take]==k).sum() for k in base])
                    high=bool(2*counts.sum()>=n)
                    top=np.flatnonzero(counts==counts.max())
                    target=int(base[top[0]]) if high and len(top)==1 else -1
                    rows.append(dict(case=c,held=h,gesture=int(new),clips=n,high=high,target=target,
                                     base=base.tolist(),held_counts=counts.tolist(),decision=dict(zip(ARMS,out.tolist()))))
    assert len(rows)+len(missing)==144
    people=[average([r for r in rows if r['held']==h]) for h in range(1,7)]
    cases=[average([r for r in rows if r['case']==c]) for c in range(2,6)]
    mean=average(rows)
    gain=lambda m:m['stable_soft']['utility']-m['plurality']['utility']
    wins_person=sum(gain(m)>1e-12 for m in people)
    wins_case=sum(gain(m)>1e-12 for m in cases)
    checks=dict(min_gain=gain(mean)>=.02,people=wins_person>=4,cases=wins_case>=3,
                yield_retained=mean['stable_soft']['yield_correct']>=mean['plurality']['yield_correct']-.05,
                positive=mean['stable_soft']['utility']>0)
    write(ROOT/'SUMMARY.json',dict(mean=mean,pooled=measures(rows),people=people,cases=cases,
                                   wins_person=wins_person,wins_case=wins_case,checks=checks,passed=all(checks.values()),
                                   rows=rows,missing=missing))


if __name__=='__main__':
    {'seal':seal,'score':score}[sys.argv[1]]()
