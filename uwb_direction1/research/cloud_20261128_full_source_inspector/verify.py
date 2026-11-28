"""Audit sealed outputs and compute the registered development results in a single release."""
import json
import math
import sys
from pathlib import Path

import numpy as np
from experiment import ROOT, FEATURES, IDS, KNOWN, PROJECT, sha, split, write


def read(path):
    return json.loads(path.read_text())


def audit():
    fingerprints={}
    with np.load(IDS) as src:
        people=src['users']
        source_ids=src['ids']
        np.testing.assert_array_equal(np.unique(people),np.arange(1,7))
        assert len(np.unique(source_ids))==len(source_ids)
    previous_roles=PROJECT/'results/cloud_20261128_attached_distance'
    old_receipt=read(previous_roles/'PRIVATE_READBACK.json')
    with np.load(FEATURES) as f:
        features=f['center'].reshape(len(f['ids']),126)
    for h in range(1,7):
        ids,tr,ca,te,_=split(h)
        np.testing.assert_array_equal(np.unique(people[tr]), sorted(set(range(1,7))-{h,h%6+1}))
        assert np.all(people[ca]==h%6+1) and np.all(people[te]==h)
        fp=ROOT/'production'/f'held{h}.npz'
        replay=ROOT/'replay'/fp.name
        cb=ROOT/'comparators'/fp.name
        assert sha(fp)==sha(replay)
        assert read(ROOT/f'train{h}.json')['source_checkpoint_sha']==old_receipt['members'][f'inspector_h{h}.pt']
        for path in (fp,cb,ROOT/f'host{h}.pt',ROOT/f'gate{h}.npz'):
            fingerprints[str(path.relative_to(ROOT))]=sha(path)
        with np.load(fp) as f, np.load(cb) as g, np.load(ROOT/f'gate{h}.npz') as gate:
            for z in (f,g):
                for name,positions in [('train',tr),('calibration',ca),('test',te)]:
                    np.testing.assert_array_equal(z[name],ids[positions])
                assert len(set(z['train'])&set(z['test']))==0 and len(set(z['calibration'])&set(z['test']))==0
                assert np.isfinite(z['scores']).all()
                np.testing.assert_array_equal(z['decision'],np.where(z['scores']>=z['thresholds'],z['pred'][:,None],-1))
            np.testing.assert_array_equal(g['pred'],f['pred'])
            expected=features[tr]
            mean=expected.mean(0)
            sd=np.maximum(expected.std(0),1e-8)
            np.testing.assert_array_equal(gate['reference'],(expected-mean)/sd)
            # Independently form all calibration distances and a sample of test distances.
            def direct(row):
                diff=(expected-features[row])/sd
                return -np.sqrt((diff*diff).sum(1).min())
            dist_cal=np.array([direct(row) for row in ca])
            base=f['cal_host']
            med=np.median(np.c_[base,dist_cal],axis=0)
            iqr=np.maximum(np.percentile(np.c_[base,dist_cal],75,axis=0)-np.percentile(np.c_[base,dist_cal],25,axis=0),1e-8)
            cal_fused=(base-med[0])/iqr[0]+(dist_cal-med[1])/iqr[1]
            cut=len(ca)-math.ceil(.95*len(ca))
            np.testing.assert_allclose(f['thresholds'],np.sort(np.c_[base,cal_fused,dist_cal],axis=0)[cut],rtol=1e-10,atol=1e-10)
            sample=np.arange(0,len(te),83)
            d=np.array([direct(row) for row in te[sample]])
            np.testing.assert_allclose(d,f['scores'][sample,2],atol=1e-10)
            np.testing.assert_allclose((f['scores'][sample,0]-med[0])/iqr[0]+(d-med[1])/iqr[1],
                                       f['scores'][sample,1],atol=1e-10)
            np.testing.assert_allclose(g['thresholds'],np.sort(np.c_[g['cal_guide'],g['cal_swap']],axis=0)[cut])
    write(ROOT/'audit.json',dict(hashes=fingerprints,matched_primary_files=6,native_decisions_preserved=True,
                                 full_calibration_independent_distances=True))


def score():
    receipt=read(ROOT/'PRIVATE_READBACK.json')
    assert all(receipt[k] for k in ('owner_only','raw_readback_verified','verified'))
    assert receipt['audit_sha256']==sha(ROOT/'audit.json')
    for name,digest in read(ROOT/'audit.json')['hashes'].items():
        assert sha(ROOT/name)==digest
    (ROOT/'score_once.lock').touch(exist_ok=False)
    arms=['original','attached','distance','nnguide','hidden_attached']
    rows=[]
    with np.load(IDS) as data:
        ids,users,labels=data['ids'],data['users'],data['labels']
    for h in range(1,7):
        y=labels[users==h]
        present=np.isin(y,KNOWN)
        with np.load(ROOT/'production'/f'held{h}.npz') as f, np.load(ROOT/'comparators'/f'held{h}.npz') as c:
            np.testing.assert_array_equal(f['test'],ids[users==h])
            pred=f['pred']
            scores=np.column_stack((f['scores'],c['scores']))
            decision=np.column_stack((f['decision'],c['decision']))
        hit=pred==y
        row=dict(held=h,train_count=len(split(h)[1]),known_count=int(present.sum()),unknown_count=int((~present).sum()),
                 class_support=np.bincount(y,minlength=12).tolist(),known_top1=float(hit[present].mean()),arms={})
        for j,a in enumerate(arms):
            conf=scores[:,j]
            ku=conf[present,None]-conf[~present]
            credit=(ku>0)+0.5*(ku==0)
            accepted=decision[:,j]>=0
            row['arms'][a]=dict(oscr=float((credit*hit[present,None]).mean()),auroc=float(credit.mean()),
                 far=float(accepted[~present].mean()),known_accept=float(accepted[present].mean()),
                 correct_known_accept=float((accepted&hit)[present].mean()),
                 accepted_by_class=np.bincount(y[accepted],minlength=12).tolist(),
                 correctly_accepted_known_by_class=np.bincount(y[accepted&hit],minlength=12).tolist())
        rows.append(row)
    metrics=('oscr','auroc','far','known_accept','correct_known_accept')
    mean={a:{m:float(np.mean([r['arms'][a][m] for r in rows])) for m in metrics} for a in arms}
    paired={}
    for a in arms:
        if a=='attached': continue
        paired[a]={}
        for m in metrics:
            delta=[100*(r['arms']['attached'][m]-r['arms'][a][m]) for r in rows]
            paired[a][m]=dict(pp=delta,mean_pp=float(np.mean(delta)),min_pp=min(delta),max_pp=max(delta),
                            strict_positive=sum(x>1e-9 for x in delta),ties=sum(abs(x)<=1e-9 for x in delta))
    old_top1=read(PROJECT/'results/cloud_20261128_attached_distance/SUMMARY.json')['summary']['inspector']['mean_native_top1_known']
    top1=float(np.mean([r['known_top1'] for r in rows]))
    p=paired['original']
    passed=(p['oscr']['mean_pp']>=1-1e-9 and paired['distance']['oscr']['mean_pp']>1e-9
            and p['oscr']['strict_positive']>=4 and p['far']['mean_pp']<0 and p['correct_known_accept']['mean_pp']>=-1-1e-9)
    write(ROOT/'SUMMARY.json',dict(rows=rows,mean=mean,paired=paired,mean_known_top1=top1,
          prior_known_top1=old_top1,above_prior_host_accuracy=top1>old_top1,gate=passed,
          worst_oscr={a:min(r['arms'][a]['oscr'] for r in rows) for a in arms}))
    print(json.dumps(dict(mean=mean,top1=top1,passed=passed)),flush=True)


if __name__=='__main__':
    if sys.argv[1]=='audit': audit()
    elif sys.argv[1]=='release': score()
    else: raise ValueError(sys.argv[1])
