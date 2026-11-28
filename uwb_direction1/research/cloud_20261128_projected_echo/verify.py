"""Validate frozen quantiles and readouts, then release the six-fold comparison once."""
import argparse
import json

import numpy as np

from experiment import ANGLES, CACHE, CONTROLS, HEADS, IDS, LEVELS, RAW, ROOT, clock, design, sha, write


def audit():
    t = clock()
    prod = ROOT/'production'
    hashes = {p.name:sha(p) for p in prod.glob('*.npz')}
    assert len(hashes)==13 and all(sha(ROOT/'replay'/k)==v for k,v in hashes.items())
    with np.load(prod/'features.npz') as f, np.load(IDS) as z:
        ids,users = z['ids'],z['users']
        np.testing.assert_array_equal(ids,f['ids'])
        bank = {k:f[k] for k in ('grid','joint','product')}
        np.testing.assert_allclose(bank['grid'].sum(axis=(2,3)),1)
        np.testing.assert_allclose(bank['joint'][:,:,:2],bank['product'][:,:,:2])
        assert all(np.isfinite(v).all() for v in bank.values())
        raw = np.load(RAW, mmap_mode='r')
        # Independently integrate cells and enumerate discrete quantiles with sorted points.
        for row in np.flatnonzero(users==3)[::199]:
            power = raw[ids[row]].astype(float)**2
            for view in range(3):
                m = np.array([[power[view,i*10:i*10+10,j*27:j*27+27].sum() for j in range(7)] for i in range(9)])
                m = m/m.sum() if m.sum()>0 else np.full_like(m,1/63)
                np.testing.assert_allclose(m,bank['grid'][row,view])
                for aidx,(a,b) in enumerate(ANGLES):
                    vals = np.array([3*a*(i-4)+4*b*(j-3) for i in range(9) for j in range(7)])
                    order = vals.argsort()
                    for k,mass in [('joint',m),('product',np.outer(m.sum(1),m.sum(0)))]:
                        cdf = mass.ravel()[order].cumsum()
                        hit = np.searchsorted(cdf,LEVELS*cdf[-1])
                        expected = vals[order[hit]]/(12*np.hypot(a,b))
                        np.testing.assert_allclose(expected,bank[k][row,view,aidx])
        for h in range(1,7):
            te = np.flatnonzero(users==h)
            tr = np.flatnonzero(~np.isin(users,[h,h%6+1]))
            with np.load(prod/f'head{h}.npz') as state, np.load(prod/f'blind{h}.npz') as blind, np.load(CACHE/f'features{h}.npz') as old:
                np.testing.assert_array_equal(state['train'],ids[tr])
                np.testing.assert_array_equal(state['validation'],ids[users==h%6+1])
                np.testing.assert_array_equal(blind['test'],ids[te])
                np.testing.assert_array_equal(blind['native'],old['test_logits'])
                for arm in HEADS:
                    x=design(arm,bank,te,old['test_x'])
                    mean,scale,bias,coef=(state[arm+'_'+k] for k in ('mean','scale','bias','coef'))
                    w=coef/scale[:,None]
                    expected=x @ w + (bias-mean @ w)
                    np.testing.assert_allclose(expected,blind[arm],atol=1e-9,rtol=1e-9)
                    np.testing.assert_array_equal(expected.argmax(1),blind[arm].argmax(1))
    write(ROOT/'audit.json',dict(hashes=hashes,independent_source_records=7,checked_readouts=36,wall_cpu=(clock()-t).tolist()))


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
        d=100*(acc['joint']-acc[a])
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
