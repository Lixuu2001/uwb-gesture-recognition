"""Verify frozen sources and probabilities before a single annotation join."""
import hashlib
import json
import tarfile
import numpy as np

from freeze import HERE, OLD, ROOT, ARCHIVE, IDS, review, read, write, sha, clock
from estimator import audit_estimate


def audit():
    tick=clock()
    fz=read(ROOT/'FREEZE.json')
    receipt=read(ROOT/'PRIVATE_READBACK.json')
    assert sha(ARCHIVE)==receipt['sha256'] and receipt['raw_readback_verified']
    assert sha(IDS)==fz['inputs']['ids'] and sha(OLD)==fz['parent']
    old=read(OLD)
    for file,digest in fz['code'].items():
        assert sha(HERE/file)==digest
    with tarfile.open(ARCHIVE) as tar:
        assert set(tar.getnames())==set(fz['members'])|{'FREEZE.json'}
        assert json.load(tar.extractfile('FREEZE.json'))==fz
        for name,digest in fz['members'].items():
            assert sha(ROOT/name)==digest==hashlib.sha256(tar.extractfile(name).read()).hexdigest()
    with np.load(IDS) as m:
        ids,users=m['ids'],m['users']
    for h in range(1,7):
        with np.load(ROOT/f'source{h}.npz') as s:
            source=sorted(set(range(1,7))-{h,h%6+1})
            np.testing.assert_equal(s['source'],source)
            for u,selected in zip(source,s['selected']):
                expected=sorted(ids[users==u],key=lambda i:hashlib.sha256(f'audit-rate-v1/{u}/{i}'.encode()).digest())[:256]
                np.testing.assert_equal(selected,expected)
                assert set(s['ids'][s['people']==u])<=set(expected)
            c=s['cells']; y=s['error']
            def smoothed(mask):
                return (1+y[mask].sum())/(2+mask.sum())
            full=np.array([smoothed(c==i) for i in range(8)])
            margin=np.array([smoothed(c%4==i) for i in range(4)])
            np.testing.assert_equal(full,s['full'])
            np.testing.assert_equal(margin,s['margin'])
        for case in range(2,6):
            name=f'case{case}_held{h}.npz'
            assert sha(review.ROOT/name)==old['files'][name]
            with np.load(ROOT/name) as f,np.load(review.ROOT/name) as q:
                np.testing.assert_equal(q['ids'],f['ids'])
                np.testing.assert_equal(q['pred'],f['pred'])
                assert set(f['ids'])<=set(ids[users==h])
                v=q['score'][0]
                # Count strictly smaller values and half the other tied values.
                if len(v):
                    ranks=np.array([(v<x).sum()+((v==x).sum()-1)/2 for x in v])
                    cells=(4*ranks/len(v)).astype(int)+4*(q['score'][2]>0)
                    np.testing.assert_equal(f['full'],full[cells])
                    np.testing.assert_equal(f['margin'],margin[cells%4])
                draws=f['draws']
                assert draws.shape==(2048,min(24,len(v)))
                assert not (np.diff(np.sort(draws,axis=1),axis=1)==0).any()
                assert not draws.size or (draws.min()>=0 and draws.max()<len(v))
    return (clock()-tick).tolist()


def exact_rmse(residual,n):
    N=len(residual)
    if n==N:
        return 0.
    x=np.asarray(residual,dtype=float)
    var=(1/n-1/N)*np.var(x,ddof=1)
    # Inclusion probabilities for one and two distinct units give the same variance.
    centered=x-x.mean()
    diag=centered@centered
    off_diag=centered.sum()**2-diag
    alt=(diag*n/N+off_diag*n*(n-1)/(N*(N-1)))/n**2
    np.testing.assert_allclose(var,alt,rtol=1e-10,atol=1e-12)
    return float(np.sqrt(var))


def evaluate(f,truth):
    ids,pred=f['ids'],f['pred']
    if not len(ids):
        return None
    labels=np.array([truth[i] for i in ids])
    err=(pred!=labels).astype(float)
    target=err.mean()
    draws=f['draws']
    n=draws.shape[1]
    stats={}
    for arm,p in [('random',np.zeros(len(ids))),('margin',f['margin']),('full',f['full'])]:
        estimate,lo,hi=audit_estimate(p,draws,err[draws])
        stats[arm]=dict(rmse=exact_rmse(err-p,n),mae=float(abs(estimate-target).mean()),
                        coverage=float(((lo<=target)&(target<=hi)).mean()),
                        width=float(np.maximum(0,hi-lo).mean()),empty=int((lo>hi).sum()))
    bias=float(f['full'].mean()-target)
    stats['predictor']=dict(rmse=abs(bias),bias=bias)
    parts=np.array_split(np.lexsort((ids,f['full'])),4)
    stratvar=sum((len(g)/len(err)*exact_rmse(err[g],min(len(g),6)))**2 for g in parts if len(g))
    stats['stratified']=dict(rmse=float(np.sqrt(stratvar)))
    known=np.isin(labels,f['base'])&(labels!=11)
    return dict(n=len(ids),errors=int(sum(err)),true_fraction=float(target),methods=stats,
                wrong_known=int(np.sum(err[known])),unknown=int(np.sum((~np.isin(labels,f['base']))&(labels!=11))),
                idle=int(sum(labels==11)),support=np.bincount(labels,minlength=12).tolist())


def group(rows,cases):
    persons=[]
    for h in range(1,7):
        part=[row['methods'] for (c,u),row in rows.items() if c in cases and u==h and row is not None]
        if not part:continue
        persons.append({arm:{k:float(np.mean([r[arm][k] for r in part])) for k in part[0][arm]} for arm in part[0]})
    means={a:{m:float(np.mean([r[a][m] for r in persons])) for m in persons[0][a]} for a in persons[0]}
    comparisons={a:dict(gain=1-means['full']['rmse']/means[a]['rmse'],
                        wins=sum(r['full']['rmse']<r[a]['rmse'] for r in persons)) for a in ('random','margin','stratified')}
    cover_min=min(row['methods']['full']['coverage'] for (c,u),row in rows.items() if c in cases and row)
    return dict(means=means,persons=persons,vs=comparisons,min_coverage=cover_min)


if __name__=='__main__':
    audit_time=audit()
    tick=clock()
    (ROOT/'score_once.lock').touch(exist_ok=False)
    with np.load(IDS) as manifest:
        truth=dict(zip(manifest['ids'],manifest['labels']))
    rows={}
    for c in range(2,6):
        for h in range(1,7):
            with np.load(ROOT/f'case{c}_held{h}.npz') as f:
                rows[c,h]=evaluate(f,truth)
    groups=[group(rows,[2]),group(rows,[3,4,5])]
    def passes(arm,cut):
        return all(g['vs'][arm]['gain']>=cut and g['vs'][arm]['wins']>=4 for g in groups)
    practical=passes('random',.20) and all(g['means']['full']['coverage']>=.90 and g['min_coverage']>=.80 for g in groups)
    result=dict(primary=groups[0],transfer=groups[1],practical=practical,
                centroid_gate=practical and passes('margin',.10),over_stratified=practical and passes('stratified',.05),
                rows={f'case{c}_held{h}':r for (c,h),r in rows.items()},
                audit_wall_cpu=audit_time,score_wall_cpu=(clock()-tick).tolist())
    write(ROOT/'SUMMARY.json',result)
    print([result[a] for a in ('practical','centroid_gate','over_stratified')])
