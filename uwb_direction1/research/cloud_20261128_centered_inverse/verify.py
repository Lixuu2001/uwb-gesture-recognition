"""Check the recurrence algebra, raw tile features, replay and frozen predictions."""
import argparse
import json
import numpy as np
from experiment import CACHE, CONTROLS, FEATURES, HEADS, IDS, RAW, ROOT, clock, inverse, design, sha, write


def direct_features(y):
    alpha=.9
    h=alpha**np.arange(90)
    out={name:np.empty((3,3,7,2)) for name in FEATURES}
    for v,view in enumerate(y):
        def integrate(q):
            dx=q[1:]/alpha-q[:-1]
            return np.vstack((np.zeros_like(q[:1]),np.cumsum(dx,axis=0)))
        projection=np.outer(h,(h @ view)/(h @ h))
        arms=dict(inverse=integrate(view),reverse=integrate(view[::-1])[::-1],
                  center=view,projected=view-projection)
        for name,x in arms.items():
            x=x-x.mean(axis=0)
            energy=np.vdot(x,x)
            for i in range(3):
                for j in range(7):
                    tile=x[30*i:30*i+30,27*j:27*j+27]
                    denominator=np.linalg.norm(tile[1:])*np.linalg.norm(tile[:-1])
                    out[name][v,i,j]=[np.vdot(tile,tile)/energy if energy else 0.,
                                       np.vdot(tile[1:],tile[:-1])/denominator if denominator else 0.]
    return out


def roundtrip():
    rng=np.random.default_rng(20261128)
    samples=rng.normal(size=(4,3,90,7))
    offset=rng.normal(size=(4,3,1,7))
    results=[]
    for raw in (samples,samples+offset):
        c=rng.normal(size=(4,3,7))
        seq=[]
        for frame in np.moveaxis(raw,2,0):
            c=.9*c+.1*frame
            seq.append(frame-c)
        result=inverse(np.stack(seq,axis=2))
        np.testing.assert_allclose(result,raw-raw.mean(axis=2,keepdims=True),atol=1e-12)
        results.append(result)
    np.testing.assert_allclose(*results,atol=1e-12)


def audit():
    start=clock()
    roundtrip()
    dest=ROOT/'production'
    hashes={p.name:sha(p) for p in dest.glob('*.npz')}
    assert len(hashes)==13 and all(sha(ROOT/'replay'/k)==v for k,v in hashes.items())
    with np.load(dest/'features.npz') as z,np.load(IDS) as archive:
        bank={k:z[k] for k in FEATURES}
        ids,users=archive['ids'],archive['users']
        np.testing.assert_array_equal(ids,z['ids'])
        assert all(np.isfinite(a).all() and a[...,0].min()>=0 and a.max()<=1+1e-12 and a[...,1].min()>=-1-1e-12 for a in bank.values())
        raw=np.load(RAW,mmap_mode='r')
        checked=np.flatnonzero(users==3)[::199]
        for row in checked:
            y=raw[ids[row]].astype(np.float64)
            for k,val in direct_features(y).items():
                np.testing.assert_allclose(val,bank[k][row],rtol=1e-10,atol=2e-12)
        for h in range(1,7):
            te=np.flatnonzero(users==h)
            tr=np.flatnonzero(~np.isin(users,[h,h%6+1]))
            with np.load(dest/f'head{h}.npz') as state,np.load(dest/f'blind{h}.npz') as blind,np.load(CACHE/f'features{h}.npz') as old:
                np.testing.assert_array_equal(ids[te],blind['test'])
                np.testing.assert_array_equal(ids[tr],state['train'])
                np.testing.assert_array_equal(ids[users==h%6+1],state['validation'])
                np.testing.assert_array_equal(old['test_logits'],blind['native'])
                for arm in HEADS:
                    x=design(arm,bank,te,old['test_x'])
                    mean,scale,bias,coef=(state[arm+'_'+k] for k in ('mean','scale','bias','coef'))
                    w=coef/scale[:,None]
                    direct=x @ w + (bias-mean @ w)
                    np.testing.assert_allclose(direct,blind[arm],atol=1e-9,rtol=1e-9)
                    np.testing.assert_array_equal(direct.argmax(1),blind[arm].argmax(1))
    write(ROOT/'audit.json',dict(hashes=hashes,raw_examples=len(checked),verified_heads=36,wall_cpu=(clock()-start).tolist()))


def release():
    t=clock()
    proof=json.loads((ROOT/'PRIVATE_READBACK.json').read_text())
    assert all(proof[k] for k in ('verified','owner_only','raw_readback_verified'))
    assert proof['audit_sha256']==sha(ROOT/'audit.json')
    for k,h in json.loads((ROOT/'audit.json').read_text())['hashes'].items():
        assert sha(ROOT/'production'/k)==h
    (ROOT/'score_once.lock').touch(exist_ok=False)
    rows=[]
    arms=(*HEADS,'native')
    with np.load(IDS) as z:
        for h in range(1,7):
            take=z['users']==h
            y=z['labels'][take]
            support=np.bincount(y,minlength=12)
            row=dict(held=h,n=len(y),support=support.tolist(),missing=np.flatnonzero(support==0).tolist())
            with np.load(ROOT/'production'/f'blind{h}.npz') as f:
                np.testing.assert_array_equal(f['test'],z['ids'][take])
                for arm in arms:
                    correct=y==f[arm].argmax(1)
                    hits=np.bincount(y[correct],minlength=12)
                    recall=[(n/k if k else None) for n,k in zip(hits,support)]
                    row[arm]=dict(accuracy=correct.mean(),present_macro=np.mean([x for x in recall if x is not None]),
                                  correct=int(correct.sum()),recall=recall)
            rows.append(row)
    acc={a:np.array([r[a]['accuracy'] for r in rows]) for a in arms}
    paired={}
    for a in CONTROLS:
        d=100*(acc['inverse']-acc[a])
        paired[a]=dict(mean=d.mean(),worst=d.min(),wins=int((d>1e-10).sum()),ties=int((abs(d)<1e-10).sum()),pp=d.tolist())
    passed=all(w['mean']>=.5-1e-10 and w['wins']>=4 and w['worst']>=-2-1e-10 for w in paired.values())
    write(ROOT/'SUMMARY.json',dict(rows=rows,mean={a:w.mean() for a,w in acc.items()},worst={a:w.min() for a,w in acc.items()},
                                  paired=paired,passed=bool(passed),scoring_wall_cpu=(clock()-t).tolist()))
    print({a:round(w.mean()*100,4) for a,w in acc.items()},paired,passed)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=('audit','release'))
    args=parser.parse_args()
    (audit if args.phase=='audit' else release)()
