"""Verify all production and replay packages before single-cohort evaluation."""
import argparse
import json
from pathlib import Path
import numpy as np
from experiment import ARMS, IDS_HASH, sha


def audit(root, source):
    assert sha(source)==IDS_HASH
    with np.load(source) as z:
        ids,users = z['ids'],z['users']
    receipts = {}
    for h in range(1,7):
        paths = [root/k/f'h{h}.npz' for k in ('production','replay')]
        with np.load(paths[0]) as a, np.load(paths[1]) as b:
            assert set(a.files)==set(b.files)
            for k in a.files:
                np.testing.assert_array_equal(a[k],b[k],strict=True)
                assert np.isfinite(a[k]).all()
            tr = ~np.isin(users,[h,h%6+1])
            for role,mask in [('train',tr),('validation',users==h%6+1),('test',users==h)]:
                np.testing.assert_array_equal(a[role],ids[mask])
            for arm in ARMS:
                assert a[arm].shape == (sum(users==h),12)
            expected = np.random.default_rng(20261029)
            for row in a['masks']:
                np.testing.assert_array_equal(row,expected.choice(270,27,replace=False))
            assert len(a['masks'])==sum(tr)
        receipts[h] = [sha(p) for p in paths]
    return receipts


def compare(a,b):
    delta = (np.array(a)-np.array(b))*100
    wins = int(sum(delta>1e-10))
    return dict(deltas_pp=delta.tolist(),mean_pp=delta.mean(),wins=wins,ties=int(sum(abs(delta)<=1e-10)),
                worst_pp=delta.min(),pass_gate=bool(delta.mean()>=.5-1e-10 and wins>=4 and delta.min()>=-2-1e-10))


def score(root,source):
    frozen=json.loads((root/'private_readback.json').read_text())
    assert frozen['verified'] and frozen['blind_sha256']==sha(root/'blind.tgz')
    receipt=audit(root,source)
    assert {str(k):v for k,v in receipt.items()}==frozen['fold_files']
    base=Path(__file__).resolve().parents[2]/'results/cloud_20261108_swad_loso6_final_result/SUMMARY.json'
    refs=json.loads(base.read_text())['all_predeclared_arm_rows']
    with np.load(source) as z:
        users,y=z['users'],z['labels']
    (root/'score_once.lock').touch(exist_ok=False)
    rows=[]
    for h in range(1,7):
        truth=y[users==h]
        support=np.bincount(truth,minlength=12)
        assert refs[h-1]['held']==h and refs[h-1]['baseline']['class_support']==support.tolist()
        row=dict(held=h,n=len(truth),support=support.tolist(),absent=np.flatnonzero(support==0).tolist())
        with np.load(root/'production'/f'h{h}.npz') as z:
            for arm in ARMS:
                pred=z[arm].argmax(1)
                correct=np.bincount(truth[truth==pred],minlength=12)
                rec=[float(k/n) if n else None for k,n in zip(correct,support)]
                row[arm]=dict(accuracy=float((pred==truth).mean()),class_recall=rec,
                               present_macro=float(np.mean([v for v in rec if v is not None])))
        row['gap64']=refs[h-1]['baseline']
        rows.append(row)
    acc={a:[row[a]['accuracy'] for row in rows] for a in (*ARMS,'gap64')}
    comparisons={a:compare(acc['cumulative'],vals) for a,vals in acc.items() if a!='cumulative'}
    s=dict(rows=rows,equal_user_accuracy={k:np.mean(v) for k,v in acc.items()},
           worst_accuracy={k:min(v) for k,v in acc.items()},paired=comparisons,
           gate=all(c['pass_gate'] for c in comparisons.values()),reference_sha256=sha(base))
    (root/'SUMMARY.json').write_text(json.dumps(s,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['audit','score'])
    p.add_argument('root',type=Path)
    p.add_argument('source',type=Path)
    args=p.parse_args()
    if args.action=='audit':
        print(json.dumps(audit(args.root,args.source)))
    else:
        score(args.root,args.source)
