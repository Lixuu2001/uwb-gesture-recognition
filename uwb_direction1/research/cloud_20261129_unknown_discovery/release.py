"""Independent pool, embedding and greedy list replay before a joint truth release."""
import hashlib
import json
import math
import sys
import resource
import tarfile
import numpy as np
from scipy.spatial.distance import cdist
from campaign import ARCHIVE,HERE,IDS,RAW,ROOT,clock,digest,inputs,jedan,read,sha,write
from selector import ARMS,BUDGET


def replay(feat,f,c,h):
    ids=f['pool']; n=len(ids)
    novelty=f['novelty']; high=sorted(range(n),key=lambda i:(-novelty[i],ids[i]))
    wt=np.array([(np.sum(novelty<z)+(np.sum(novelty==z)+1)/2)/n for z in novelty])
    np.testing.assert_equal(wt,f['weights'])
    # Euclidean distance of normalized features, converted to cosine distance.
    norm=feat.transpose(1,0,2).astype(float)
    norm/=np.maximum(np.linalg.norm(norm,axis=2,keepdims=True),1e-12)
    distances=np.clip(1-norm@norm.swapaxes(1,2),0,2)
    for values,d in zip(norm,distances):
        check=cdist(values,values,'sqeuclidean')*.5
        if np.all(np.linalg.norm(values,axis=1)>0.99999):
            np.testing.assert_allclose(d,check,rtol=1e-8,atol=1e-12)
        np.fill_diagonal(d,0)
    tri=distances[:,np.triu_indices(n,1)[0],np.triu_indices(n,1)[1]]
    bw=np.array([np.median(v[v>0]) if np.any(v>0) else 1. for v in tri])
    np.testing.assert_allclose(bw,f['bandwidth'])
    sim=np.exp(-distances/bw[:,None,None]); pooled=sim.mean(0,keepdims=True)
    def greedy(matrix,w,rows):
        selected=[]; best=np.zeros(matrix.shape[:2])
        for _ in range(BUDGET):
            # Check absolute mass independently; rank by the frozen marginal
            # objective to avoid losing last-bit differences to a common offset.
            absolute=np.einsum('vij,i->j',np.maximum(matrix,best[:,:,None]),w)
            increment=np.clip(matrix-best[:,:,None],0,None).sum(0)
            value=np.sum(increment*w[:,None],axis=0)
            np.testing.assert_allclose(absolute,value+(best*w).sum(),atol=1e-10,rtol=1e-12)
            value[selected]=-np.inf
            j=int(value.argmax());selected.append(j)
            best=matrix[:,:,selected].max(2)
        return list(rows[selected])
    selected=[greedy(sim,wt,ids),greedy(sim,np.ones(n),ids),greedy(pooled,wt,ids)]
    far=[high[0]]; dist=distances.mean(0)
    for _ in range(BUDGET-1):
        far.append(max((j for j in range(n) if j not in far),key=lambda j:min(dist[j,i] for i in far)))
    draw=sorted(ids,key=lambda i:hashlib.sha256(f'discovery-v1/{c}/{h}/{i}'.encode()).hexdigest())[:BUDGET]
    subset=np.array(sorted(high[:math.ceil(n/2)]))
    selected.extend([ids[far],ids[high[:BUDGET]],draw,greedy(pooled[:,subset][:,:,subset],np.ones(len(subset)),ids[subset])])
    np.testing.assert_equal(selected,f['selected'])


def audit():
    t=clock(); pin=read(ROOT/'FREEZE.json'); receipt=read(ROOT/'PRIVATE_READBACK.json')
    assert receipt['owner_only'] and receipt['raw_readback_verified'] and receipt['sha256']==sha(ARCHIVE)
    assert sha(IDS)==pin['pins']['ids'] and sha(RAW)==pin['pins']['raw']
    assert set(pin['files'])=={f'case{c}_held{h}.npz' for c in range(2,6) for h in range(1,7)}|{'pilot.json'}
    for k,d in pin['code'].items():assert sha(HERE/k)==d
    raw=np.load(RAW,mmap_mode='r');jedan.init()
    with tarfile.open(ARCHIVE) as tar,np.load(IDS) as m:
        assert set(tar.getnames())==set(pin['files'])|{'FREEZE.json'}
        assert json.load(tar.extractfile('FREEZE.json'))==pin
        for name,d in pin['files'].items():
            assert sha(ROOT/name)==d==hashlib.sha256(tar.extractfile(name).read()).hexdigest()
            if name=='pilot.json':continue
            c,h=int(name[4]),int(name.split('held')[1][0])
            feat,cell=inputs(raw,c,h,m)
            with np.load(ROOT/name) as f:
                for k,v in cell.items():np.testing.assert_equal(v,f[k])
                assert digest(feat)==f['feature_digest'].item()
                replay(feat,f,c,h)
    return (clock()-t).tolist()


def metrics(f,lookup):
    pool=f['pool'];base=set(f['base']);n=len(pool)
    y=np.array([lookup[i] for i in pool])
    labels,counts=np.unique(y,return_counts=True)
    unknown={k:int(m) for k,m in zip(labels,counts) if k!=11 and k not in base}
    assert len(y)>=BUDGET
    stats={}
    for arm,selected in zip(ARMS,f['selected']):
        ys=[lookup[i] for i in selected]
        active=[k for k in ys if k!=11 and k not in base]
        found=len(set(active));idle=ys.count(11);known=BUDGET-len(active)-idle
        stats[arm]=dict(distinct=found,fraction=found/len(unknown) if unknown else None,known=known,idle=idle,
                        duplicate=len(active)-found,wasted=BUDGET-found)
    ways=math.comb(n,BUDGET)
    found=sum(1-math.comb(n-count,BUDGET)/ways for count in unknown.values())
    active=BUDGET*sum(unknown.values())/n
    idle=BUDGET*int((y==11).sum())/n
    stats['uniform_expected']=dict(distinct=found,fraction=found/len(unknown) if unknown else None,known=BUDGET-active-idle,
        idle=idle,duplicate=active-found,wasted=BUDGET-found)
    return dict(pool=n,discoverable=len(unknown),base=f['base'].tolist(),pool_support=np.bincount(y,minlength=12).tolist(),
                stats=stats,encoder_cost=f['encoder_and_input_cost'].tolist(),selection_cost=f['selection_cost'].tolist())


def mean_defined(values):
    valid=[v for v in values if v is not None]
    return float(np.mean(valid)) if valid else None


def aggregate(cells,cases):
    by_person=[]
    for h in range(1,7):
        rows=[cells[f'case{c}_held{h}']['stats'] for c in cases]
        by_person.append({a:{k:mean_defined([r[a][k] for r in rows]) for k in metrics} for a,metrics in rows[0].items()})
    means={a:{k:mean_defined([p[a][k] for p in by_person]) for k in metrics} for a,metrics in by_person[0].items()}
    paired={}
    for a in means:
        differences=[p['view_weighted']['distinct']-p[a]['distinct'] for p in by_person]
        paired[a]=dict(mean=float(np.mean(differences)),wins=sum(d>0 for d in differences),minimum=min(differences),per_person=differences)
    practical=paired['uniform_expected']['mean']>=.5 and paired['uniform_expected']['wins']>=4
    incremental=all(paired[a]['mean']>=.25 and paired[a]['wins']>=4 for a in ('view_unweighted','pooled_weighted','farthest','novelty','filtered'))
    return dict(by_person=by_person,means=means,paired=paired,practical=practical,incremental=incremental)


if __name__=='__main__':
    resource.setrlimit(resource.RLIMIT_CPU,(900,900))
    lock=ROOT/'score_once.lock'
    if (ROOT/'SUMMARY.json').exists():
        raise SystemExit('Result already released')
    resume=sys.argv[1:]==['--resume-empty-class-pool']
    if resume:
        assert lock.exists() and sha(ARCHIVE)=='9bde94bd5dae71b1e74d2049f7970bec6cf57f10d8a6c9a0c42c621cb47b1c0b'
        (ROOT/'resume_empty_class_pool.lock').touch(exist_ok=False)
    else:
        assert not sys.argv[1:] and not lock.exists()
    elapsed=audit()
    if not resume:
        lock.touch(exist_ok=False)
    t=clock()
    with np.load(IDS) as m:
        truth=dict(zip(m['ids'],m['labels']))
    cells={}
    for path in sorted(ROOT.glob('case*.npz')):
        with np.load(path) as f:cells[path.stem]=metrics(f,truth)
    write(ROOT/'SUMMARY.json',dict(all_cases=aggregate(cells,range(2,6)),
        by_case={c:aggregate(cells,[c]) for c in range(2,6)},cells=cells,
        audit_wall_cpu=elapsed,score_wall_cpu=(clock()-t).tolist()))
