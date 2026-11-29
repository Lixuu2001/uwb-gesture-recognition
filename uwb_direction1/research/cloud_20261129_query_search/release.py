"""Re-encode each cell and verify every ranking before releasing held labels."""
import hashlib
import json
import resource
import tarfile
import numpy as np
from campaign import ARCHIVE,HERE,IDS,RAW,ROOT,cell,clock,jedan,read,sha,write
from retrieval import ARMS,K


def audit():
    t=clock()
    pin=read(ROOT/'FREEZE.json'); receipt=read(ROOT/'PRIVATE_READBACK.json')
    assert sha(ARCHIVE)==receipt['sha256'] and receipt['owner_only'] and receipt['raw_readback_verified']
    assert sha(IDS)==pin['pins']['ids'] and sha(RAW)==pin['pins']['raw']
    for name,d in pin['code'].items():assert sha(HERE/name)==d
    assert set(pin['files'])=={f'case{c}_held{h}.npz' for c in range(2,6) for h in range(1,7)}|{'pilot.json'}
    raw=np.load(RAW,mmap_mode='r');jedan.init()
    with tarfile.open(ARCHIVE) as tar,np.load(IDS) as m:
        assert set(tar.getnames())==set(pin['files'])|{'FREEZE.json'}
        assert json.load(tar.extractfile('FREEZE.json'))==pin
        for name,d in pin['files'].items():
            assert sha(ROOT/name)==d==hashlib.sha256(tar.extractfile(name).read()).hexdigest()
            if name=='pilot.json':continue
            c,h=int(name[4]),int(name.split('held')[1][0])
            again=cell(c,h,raw,m)
            with np.load(ROOT/name) as f:
                for k,v in again.items():
                    if k not in ('selection_cost','total'):np.testing.assert_equal(v,f[k])
                sim=f['cosines']; avg_sim=sum(sim)/3.
                independent=[avg_sim,2*avg_sim-f['pooled_bias'],2*avg_sim-f['view_bias'],*sim]
                order=f['order']; cuts=f['cuts']; pool=f['pool']
                for arm,(scores,val) in enumerate(zip(independent,f['val_scores'])):
                    cut=sorted(val.max(1),reverse=True)[len(val)//20] if val.shape[1] else np.inf
                    np.testing.assert_equal(cut,cuts[arm])
                    for q,row in enumerate(scores):
                        ranking=np.lexsort((pool,-row))
                        np.testing.assert_equal(ranking,order[arm,q])
    return (clock()-t).tolist()


def avg(values):
    ok=[v for v in values if v is not None]
    return float(np.mean(ok)) if ok else None


def outcome(row,order,cut,relevant):
    hit=relevant[order];support=int(hit.sum());first=int(hit[:K].sum())
    kept=order[row[order]>cut][:K]
    absent=order[(~hit)&(row[order]>cut)][:K]
    return dict(p8=first/K,recall8=first/support if support else None,
        ap=float((hit.cumsum()[hit]/(np.flatnonzero(hit)+1)).mean()) if support else None,
        has_correct=float(np.any(relevant[kept])) if support else None,
        returned=len(kept),correct=int(relevant[kept].sum()),absent_any=float(bool(len(absent))),absent_n=len(absent),
        natural_absent_any=float(bool(len(kept))) if not support else None)


def evaluate(f,truth):
    y=np.array([truth[i] for i in f['pool']]); query_y=f['query_y']
    pool_n=len(y)
    cos=f['cosines']; mean_cos=cos.mean(0)
    score=[mean_cos,2*mean_cos-f['pooled_bias'],2*mean_cos-f['view_bias'],*cos]
    order=f['order'];cuts=f['cuts']; query_ids=f['query']
    stats={};queries=[]
    for j,target in enumerate(query_y):
        relevant=y==target
        queries.append(dict(query=int(query_ids[j]),target=int(target),support=int(relevant.sum()),
            uniform_p8=float(relevant.mean()),
            arms={a:outcome(score[i][j],order[i,j],cuts[i],relevant) for i,a in enumerate(ARMS)}))
    for arm in ARMS:
        stats[arm]={}
        for metric in queries[0]['arms'][arm]:
            stats[arm][metric]=avg([avg([r['arms'][arm][metric] for r in queries if r['target']==k]) for k in set(query_y)])
    stats['uniform']={'p8':avg([avg([r['uniform_p8'] for r in queries if r['target']==k]) for k in set(query_y)])}
    return dict(pool=pool_n,queried_classes=sorted(set(map(int,query_y))),base=f['base'].tolist(),
        support=np.bincount(y,minlength=12).tolist(),queries=queries,stats=stats,total=f['total'].tolist(),
        selection_cost=f['selection_cost'].tolist())


def agg(cells,cases):
    persons=[]
    for h in range(1,7):
        entries=[cells[f'case{c}_held{h}']['stats'] for c in cases]
        persons.append({a:{k:avg([e[a][k] for e in entries]) for k in metrics} for a,metrics in entries[0].items()})
    means={a:{k:avg([p[a][k] for p in persons]) for k in metrics} for a,metrics in persons[0].items()}
    paired={}
    for arm in means:
        changes=[p['view_correction']['p8']-p[arm]['p8'] for p in persons]
        paired[arm]=dict(mean=avg(changes),wins=sum(d>1e-12 for d in changes),worst=min(changes),per_person=changes)
    u=paired['uniform'];p=means['view_correction']
    return dict(persons=persons,means=means,paired=paired,practical=u['mean']>=.1 and u['wins']>=4,
        incremental=all(paired[a]['mean']>=.02 and paired[a]['wins']>=4 for a in ('cosine','pooled_correction')),
        abstention=p['absent_any']<=.1 and p['has_correct'] is not None and p['has_correct']>=.5)


if __name__=='__main__':
    resource.setrlimit(resource.RLIMIT_CPU,(900,900))
    assert not (ROOT/'score_once.lock').exists()
    audit_time=audit();(ROOT/'score_once.lock').touch(exist_ok=False);t=clock()
    with np.load(IDS) as m:truth=dict(zip(m['ids'],m['labels']))
    cells={}
    for path in sorted(ROOT.glob('case*.npz')):
        with np.load(path) as f:cells[path.stem]=evaluate(f,truth)
    write(ROOT/'SUMMARY.json',dict(cells=cells,all_cases=agg(cells,range(2,6)),
        by_case={c:agg(cells,[c]) for c in range(2,6)},audit_wall_cpu=audit_time,score_wall_cpu=(clock()-t).tolist()))
