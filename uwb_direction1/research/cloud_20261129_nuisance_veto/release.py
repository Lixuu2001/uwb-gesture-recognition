"""Independent numerical replay and one aggregate scoring pass on frozen vetoes."""
import hashlib
import json
import tarfile
import numpy as np
from campaign import ARCHIVE, HERE, IDS, ROOT, clock, read, sha, write

ARMS = ('two_views','nearest','mean_relative','independent','hash','command_only')


def replay_scores(p,n):
    # Axes are examples, views, events in this reconstruction.
    n = n.transpose(1,2,0).astype(float)
    p = p.T.astype(float)
    rel = (p-n)/(p+n+1e-8)
    middle = np.sort(rel,axis=1)[:,1,:]
    return np.stack([middle.max(0),(-n.sum(1)/3).max(0),
                     (rel.sum(1)/3).max(0),np.sort(rel.max(0),axis=0)[1]])


def audit():
    t=clock()
    pin=read(ROOT/'FREEZE.json')
    receipt=read(ROOT/'PRIVATE_READBACK.json')
    assert receipt['raw_readback_verified'] and receipt['owner_only'] and receipt['sha256']==sha(ARCHIVE)
    assert sha(IDS)==pin['ids']
    assert set(pin['files'])=={f'case{c}_held{h}.npz' for c in range(2,6) for h in range(1,7)}|{'pilot.json'}
    for name,digest in pin['code'].items():
        assert sha(HERE/name)==digest
    with tarfile.open(ARCHIVE) as tar, np.load(IDS) as m:
        assert set(tar.getnames())==set(pin['files'])|{'FREEZE.json'}
        assert json.load(tar.extractfile('FREEZE.json'))==pin
        for name,digest in pin['files'].items():
            assert sha(ROOT/name)==digest==hashlib.sha256(tar.extractfile(name).read()).hexdigest()
            if name=='pilot.json':
                continue
            cell=name[:-4]; h=int(cell[-1])
            with np.load(ROOT/name) as f:
                np.testing.assert_equal(f['ids'],m['ids'][m['users']==h])
                src=~np.isin(m['users'],[h,h%6+1])
                assert set(f['shots'].ravel())|set(f['train'])<=set(m['ids'][src])
                assert set(f['cal_ids'])<=set(f['val'])<=set(m['ids'][m['users']==h%6+1])
                native=f['native']; issued=native[native>=0]; ids=f['ids'][native>=0]
                op=f['online']; matched=f['matched']; vn=f['vn']; tn=f['tn']
                for j,k in enumerate(f['nuisance']):
                    cal=replay_scores(f['vp'],vn[j]); test=replay_scores(f['tp'],tn[j])
                    cuts=np.array([sorted(v,reverse=True)[len(v)//50] if len(v) else np.inf for v in cal])
                    np.testing.assert_allclose(cuts,f['cuts'][j],rtol=1e-12,atol=1e-12)
                    np.testing.assert_equal(test>cuts[:,None],op[j])
                    n=int(op[j,0].sum())
                    np.testing.assert_equal(op[j,0],matched[j,0])
                    for a in range(1,4):
                        pick=sorted(range(len(ids)),key=lambda i:(-test[a,i],ids[i]))[:n]
                        np.testing.assert_equal(sorted(pick),np.flatnonzero(matched[j,a]))
                    hashed=[hashlib.sha256(f'20261129/nuisance/{cell}/{k}/{sid}'.encode()).hexdigest() for sid in ids]
                    ranking=np.argsort(hashed)
                    np.testing.assert_equal(np.sort(ranking[:n]),np.flatnonzero(matched[j,4]))
                    for label in set(issued):
                        group=ranking[issued[ranking]==label]
                        cnt=op[j,0,group].sum()
                        np.testing.assert_equal(np.sort(group[:cnt]),np.flatnonzero((issued==label)&matched[j,5]))
    return (clock()-t).tolist()


def avg(x):
    values=[v for v in x if v is not None]
    return float(np.mean(values)) if values else None


def evaluate(f,y):
    base,native=f['base'],f['native']
    known=np.isin(y,base)&(y!=11)
    idle=y==11
    novel=~np.isin(y,base)&~idle
    active=native>=0
    result={}
    for j,k in enumerate(f['nuisance']):
        target=y==k
        other=novel&~target
        masks=dict(known=known,target=target,other=other,idle=idle)
        metrics={};counts={}
        arm_masks={'native':np.zeros(active.sum(),bool)}
        for mode in ('online','matched'):
            for arm,mask in zip(ARMS,f[mode][j]):
                arm_masks[mode+'_'+arm]=mask
        for arm,mask in arm_masks.items():
            out=native.copy()
            out[np.flatnonzero(active)[mask]]=-1
            row={}; count={}
            for key,which in masks.items():
                event=(out==y) if key=='known' else (out>=0)
                count[key]=int(event[which].sum())
                row[key]=count[key]/int(which.sum()) if which.any() else None
            row['macro_known']=avg([float(np.mean(out[y==g]==g)) for g in base if g!=11 and (y==g).any()])
            row['veto_rate']=float(mask.sum()/len(y))
            count['veto']=int(mask.sum())
            metrics[arm]=row; counts[arm]=count
        result[int(k)]=dict(support={s:int(mask.sum()) for s,mask in masks.items()},metrics=metrics,counts=counts)
    return dict(support=np.bincount(y,minlength=12).tolist(),enrollments=result,
                total=f['total'].tolist(),attachment=f['attachment'].tolist())


def aggregate(cells,cases):
    persons=[]
    for h in range(1,7):
        case_rows=[]
        for c in cases:
            r=[e['metrics'] for e in cells[f'case{c}_held{h}']['enrollments'].values()]
            case_rows.append({arm:{k:avg([x[arm][k] for x in r]) for k in metric} for arm,metric in r[0].items()})
        persons.append({arm:{k:avg([v[arm][k] for v in case_rows]) for k in metric}
                        for arm,metric in case_rows[0].items()})
    means={arm:{k:avg([p[arm][k] for p in persons]) for k in metric} for arm,metric in persons[0].items()}
    paired={}
    for base in ['native']+['matched_'+a for a in ARMS[1:]]:
        diffs={}
        for metric in ('target','known'):
            v=[p[base][metric]-p['online_two_views'][metric] for p in persons]
            diffs[metric]=dict(mean=avg(v),min=min(v),max=max(v),wins=sum(value>0 for value in v),per_person=v)
        paired[base]=diffs
    a=paired['native']
    practical=(a['target']['mean']>=.1 and a['target']['wins']>=4 and a['known']['mean']<=.02 and a['known']['max']<=.05)
    incremental=all(x['target']['mean']>=.02 and x['target']['wins']>=4 and x['known']['mean']<=.01
                    for k,x in paired.items() if k!='native')
    return dict(means=means,persons=persons,paired=paired,practical=practical,incremental=incremental)


if __name__=='__main__':
    audit_cost=audit()
    (ROOT/'score_once.lock').touch(exist_ok=False)
    start=clock()
    with np.load(IDS) as manifest:
        lookup=dict(zip(manifest['ids'],manifest['labels']))
    cells={}
    for path in sorted(ROOT.glob('case*.npz')):
        with np.load(path) as f:
            cells[path.stem]=evaluate(f,np.array([lookup[i] for i in f['ids']]))
    write(ROOT/'SUMMARY.json',dict(cells=cells,all_cases=aggregate(cells,range(2,6)),
        by_case={c:aggregate(cells,[c]) for c in range(2,6)},
        audit_wall_cpu=audit_cost,score_wall_cpu=(clock()-start).tolist()))
