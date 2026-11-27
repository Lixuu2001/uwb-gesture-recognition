"""Blind recovery checks, independent training replay verification, and joint score."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from worker import ROOT,PROJECT,DATA,IDS,ARMS,SEED,setup,infer,make_model,dump,sha


def pred_equal(a,b,exact):
    assert a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    np.testing.assert_array_equal(a.argmax(1),b.argmax(1))
    if exact:np.testing.assert_array_equal(a,b)
    err=float(np.max(np.abs(a-b)))
    assert err<=1e-4
    return err


def audit():
    setup()
    raw=np.load(DATA,mmap_mode='r')
    with np.load(IDS) as z:ids,u=z['ids'],z['users']
    model=make_model('gap',SEED)
    log=[]
    for h in range(1,7):
        te=ids[u==h]
        va=ids[u==h%6+1]
        tr=ids[~np.isin(u,[h,h%6+1])]
        base=ROOT/'base'/f'h{h}'
        model.load_state_dict(torch.load(base/'best.pt',map_location='cpu',weights_only=False)['model'])
        with np.load(base/'predictions_unscored.npz') as z:
            np.testing.assert_array_equal(z['ids'],te)
            err=pred_equal(infer(model,raw,te),z['logits'],False)
        log.append(dict(held=h,arm='original',max_abs=err,model=sha(base/'best.pt'),output=sha(base/'predictions_unscored.npz')))
        for arm in ARMS:
            prod,replay=[ROOT/stage/arm/f'h{h}' for stage in ('production','replay')]
            a,b=[torch.load(d/'model.pt',weights_only=True,map_location='cpu') for d in (prod,replay)]
            assert set(a)==set(b) and all(torch.equal(a[k],b[k]) for k in a)
            np.testing.assert_array_equal(np.load(prod/'steps.npy')[:,:2],np.load(replay/'steps.npy')[:,:2])
            model.load_state_dict(a,strict=True)
            with np.load(prod/'blind.npz') as z,np.load(replay/'blind.npz') as zz:
                for k in z:np.testing.assert_array_equal(z[k],zz[k])
                for k,expect in [('train',tr),('validation',va),('test',te)]:np.testing.assert_array_equal(z[k],expect)
                np.testing.assert_array_equal(np.sort(z['order']),np.sort(tr))
                err=pred_equal(infer(model,raw,te),z['logits'],True)
            log.append(dict(held=h,arm=arm,max_abs=err,model=sha(prod/'model.pt'),output=sha(prod/'blind.npz'),replay_equal=True))
    dump(ROOT/'BLIND_AUDIT.json',log)


def score():
    proof=json.loads((ROOT/'PRIVATE_READBACK.json').read_text())
    assert proof['verified'] and proof['audit_sha256']==sha(ROOT/'BLIND_AUDIT.json')
    with np.load(IDS) as z:ids,u,y=z['ids'],z['users'],z['labels']
    references=json.loads((PROJECT/'results/cloud_20261108_swad_loso6_final_result/SUMMARY.json').read_text())['all_predeclared_arm_rows']
    rows=[]
    sources=json.loads((ROOT/'BLIND_AUDIT.json').read_text())
    assert len(sources)==24
    for entry in sources:
        h,arm=entry['held'],entry['arm']
        path=ROOT/'base'/f'h{h}'/'predictions_unscored.npz' if arm=='original' else ROOT/'production'/arm/f'h{h}'/'blind.npz'
        assert sha(path)==entry['output']
    (ROOT/'SCORE_ONCE.lock').touch(exist_ok=False)
    for h in range(1,7):
        te=u==h
        truth=y[te]
        support=np.bincount(truth,minlength=12)
        row=dict(held=h,n=len(truth),support=support.tolist(),missing=np.flatnonzero(support==0).tolist())
        for arm in ('original',*ARMS):
            p=ROOT/'base'/f'h{h}'/'predictions_unscored.npz' if arm=='original' else ROOT/'production'/arm/f'h{h}'/'blind.npz'
            with np.load(p) as z:
                np.testing.assert_array_equal(z['ids' if arm=='original' else 'test'],ids[te])
                hit=z['logits'].argmax(1)==truth
            correct=np.bincount(truth[hit],minlength=12)
            recall=[float(k/n) if n else None for k,n in zip(correct,support)]
            row[arm]=dict(accuracy=float(hit.mean()),present_macro=float(np.mean([v for v in recall if v is not None])),class_recall=recall)
        assert abs(row['original']['accuracy']-references[h-1]['baseline']['accuracy'])<1e-12
        rows.append(row)
    values={a:np.array([r[a]['accuracy'] for r in rows]) for a in ('original',*ARMS)}
    paired={}
    for arm in ('original','clean','incoherent'):
        d=values['coherent']-values[arm]
        paired[arm]=dict(delta_pp=(100*d).tolist(),mean_pp=100*d.mean(),worst_pp=100*d.min(),
                         wins=int(sum(d>1e-12)),ties=int(sum(abs(d)<=1e-12)),
                         passed=bool(d.mean()>=.005-1e-12 and sum(d>1e-12)>=4 and d.min()>=-.02-1e-12))
    dump(ROOT/'SUMMARY.json',dict(rows=rows,equal_user_mean={k:v.mean() for k,v in values.items()},
                                  worst={k:v.min() for k,v in values.items()},paired=paired,
                                  gate=all(s['passed'] for s in paired.values())))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['audit','score'])
    a=parser.parse_args()
    (audit if a.action=='audit' else score)()
