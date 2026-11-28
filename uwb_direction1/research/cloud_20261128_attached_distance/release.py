"""Release the three paired studies after independent replay and private readback."""
from pathlib import Path
import sys
import json
import numpy as np
from frozen_hosts import ROOT, IDS, sha
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'original/project'))
from config import OSR_TEST_CASES

ARMS=('host','attached','distance')


def credit(scores,neg):
    ordered=np.sort(neg)
    lo=np.searchsorted(ordered,scores,'left')
    hi=np.searchsorted(ordered,scores,'right')
    return (lo+hi)/(2*len(neg))


def risk_coverage(score,wrong):
    # Discrete mean risk over all prefixes, taking the expected ordering inside ties.
    order=np.argsort(-score,kind='stable')
    values=score[order]
    start=np.r_[0,np.flatnonzero(np.diff(values)!=0)+1]
    count=np.diff(np.r_[start,len(values)])
    group_rate=np.add.reduceat(wrong[order].astype(float),start)/count
    return float(np.mean(np.cumsum(np.repeat(group_rate,count))/np.arange(1,len(score)+1)))


def main():
    with np.load(IDS) as z:
        ids,users,y=z['ids'],z['users'],z['labels']
    proof=json.loads((ROOT/'PRIVATE_READBACK.json').read_text())
    audit=json.loads((ROOT/'audit.json').read_text())
    assert proof['verified'] and proof['raw_readback_verified'] and proof['owner_only']
    assert proof['audit_sha256']==sha(ROOT/'audit.json')
    for name,digest in audit['hashes'].items():
        assert sha(ROOT/'production'/name)==digest
    (ROOT/'score_once.lock').touch(exist_ok=False)
    rows=[]
    for name in sorted(audit['hashes']):
        h=int(Path(name).stem[-1])
        host='fixed_tail' if name.startswith('tail') else 'inspector' if name.startswith('inspector') else 'osnn'
        case=int(name[4]) if host=='osnn' else 1
        with np.load(ROOT/'production'/name) as f:
            np.testing.assert_array_equal(f['test'],ids[users==h])
            target=y[users==h]
            known=np.ones(len(target),bool) if host=='fixed_tail' else np.isin(target,OSR_TEST_CASES[case-1]['known'])
            correct=f['pred']==target
            row=dict(host=host,held=h,case=case if host!='fixed_tail' else None,n=len(target),known=int(known.sum()),
                     unknown=int((~known).sum()),class_support=np.bincount(target,minlength=12).tolist(),
                     native_top1_known=float(correct[known].mean()),metrics={})
            for j,arm in enumerate(ARMS):
                score=f['scores'][:,j]
                accept=f['decision'][:,j]>=0
                m=dict(known_coverage=float(accept[known].mean()),correct_known_accepted=float((accept&correct)[known].mean()))
                if host=='fixed_tail':
                    m.update(wrong_accepted=float((accept&~correct).mean()),accepted_risk=float((~correct)[accept].mean()),
                             error_auroc=float(credit(-score[~correct],-score[correct]).mean()),
                             aurc=risk_coverage(score,~correct))
                else:
                    c=credit(score[known],score[~known])
                    m.update(far=float(accept[~known].mean()),oscr=float((c*correct[known]).mean()),auroc=float(c.mean()))
                row['metrics'][arm]=m
            rows.append(row)
    summary={}
    for host in ('fixed_tail','inspector','osnn'):
        select=[r for r in rows if r['host']==host]
        def avg(cells):
            return {a:{k:float(np.mean([r['metrics'][a][k] for r in cells])) for k in cells[0]['metrics'][a]} for a in ARMS}
        people=[avg([r for r in select if r['held']==h]) for h in range(1,7)]
        summary[host]=dict(mean=avg(select),people=people,
                         mean_native_top1_known=float(np.mean([r['native_top1_known'] for r in select])),
                         attached_minus_host_pp={k:[100*(person['attached'][k]-person['host'][k]) for person in people]
                                                 for k in people[0]['host']})
    (ROOT/'SUMMARY.json').write_text(json.dumps(dict(rows=rows,summary=summary),indent=2,allow_nan=False))

if __name__=='__main__': main()
