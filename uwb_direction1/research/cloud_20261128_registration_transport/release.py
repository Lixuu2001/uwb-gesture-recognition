"""Release the frozen 48 paired settings once after raw readback."""
import hashlib
import tarfile
import numpy as np
from cell import ROOT, IDS, read, write, sha, previous
from seal import ARCHIVE


def rows_for(case,h,labels):
    with np.load(ROOT/f'case{case}_held{h}'/'routing.npz') as f:
        y=np.asarray([labels[idx] for idx in f['test']])
        base,new=f['classes'],f['novel']
        rows=[]
        for i,reg in enumerate(new):
            b,n,u=[np.isin(y,c) for c in [base,reg,new[1-i]]]
            assert np.all(b.astype(int)+n+u==1)
            row=dict(case=case,held=h,assignment='AB'[i],classes=[base.tolist(),reg.tolist(),new[1-i].tolist()],
                     class_support=np.bincount(y,minlength=12).tolist(),arms={})
            for j,key in enumerate(previous.ARMS):
                p=f['decisions'][i,:,j]
                correct=(p==y)
                bc,nc,far=correct[b].mean(),correct[n].mean(),(p[u]>=0).mean()
                row['arms'][key]=dict(base_correct=bc,new_correct=nc,residual_far=far,utility=(bc+nc+1-far)/3,
                                      base_as_new=np.isin(p[b],reg).mean())
            released=f['decisions'][i,:,0]>=0
            reached=n & ~released
            hits=(f['decisions'][i,:,2]==y)&reached
            row['new_counts']=dict(available=int(n.sum()),reached=int(reached.sum()),correct=int(hits.sum()))
            sets=f['dist'][:,np.r_[0:6,6+3*i:9+3*i]]<=f['q']
            contains=((y[:,None]==np.r_[base,reg])&sets).any(1)
            row['sets']={name:dict(contains_truth=contains[g].mean(),empty=(sets[g].sum(1)==0).mean(),
                                   singleton=(sets[g].sum(1)==1).mean(),mean_size=sets[g].sum(1).mean())
                         for name,g in [('base',b),('new',n),('residual',u)]}
            rows.append(row)
        return rows


def averages(rows):
    return {arm:{k:np.mean([r['arms'][arm][k] for r in rows]) for k in rows[0]['arms'][arm]} for arm in previous.ARMS}


def release():
    receipt=read(ROOT/'PRIVATE_READBACK.json')
    assert receipt['sha256']==sha(ARCHIVE) and receipt['raw_readback_verified'] and receipt['owner_only']
    members={**read(ROOT/'audit.json')['members'],'audit.json':receipt['audit_sha256']}
    with tarfile.open(ARCHIVE) as tar:
        assert set(tar.getnames())==set(members)
        for name,digest in members.items():
            assert hashlib.file_digest(tar.extractfile(name),'sha256').hexdigest()==digest==sha(ROOT/name)
    assert sha(IDS)==read(ROOT/'pilot.json')['inputs']['ids']
    (ROOT/'score_once.lock').touch(exist_ok=False)
    with np.load(IDS) as f:
        labels=dict(zip(f['ids'],f['labels']))
    rows=[r for c in range(2,6) for h in range(1,7) for r in rows_for(c,h,labels)]
    overall=averages(rows)
    by_person=[averages([r for r in rows if r['held']==h]) for h in range(1,7)]
    by_case=[averages([r for r in rows if r['case']==c]) for c in range(2,6)]
    diff=lambda x:x['base_first']['utility']-x['joint']['utility']
    a,j=overall['base_first'],overall['joint']
    criteria=dict(mean_gain=diff(overall)>=.01,people=sum(diff(p)>0 for p in by_person)>=4,
                  cases=sum(diff(c)>0 for c in by_case)>=3,new_recall=a['new_correct']>=.2,
                  base_retention=a['base_correct']>=overall['base_only']['base_correct'],
                  residual_far=a['residual_far']<=j['residual_far']+.02)
    write(ROOT/'SUMMARY.json',dict(rows=rows,means=overall,people=by_person,cases=by_case,
                                   criteria={k:bool(v) for k,v in criteria.items()},passed=all(criteria.values())))


if __name__=='__main__':
    release()
