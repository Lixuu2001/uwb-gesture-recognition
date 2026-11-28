"""Single release of the jointly frozen 24-cell transport comparison."""
import json
from pathlib import Path

import numpy as np
from worker import ROOT, IDS, sha, write

ARMS=('native','attached','distance','nnguide','learned_attached')
METRICS=('oscr','auroc','unknown_far','known_accept','correct_known_accept')


def summarize(rows):
    return {a:{m:float(np.mean([r['arms'][a][m] for r in rows])) for m in METRICS} for a in ARMS}


def effect(summary,metric,other='native'):
    return 100*(summary['attached'][metric]-summary[other][metric])


def metrics(conf,threshold,pred,y,known):
    k=np.isin(y,known)
    accept=conf>=threshold
    correct=pred==y
    # Mann–Whitney pair credit, calculated by binary search on sorted unknowns.
    unknown=np.sort(conf[~k])
    lo=np.searchsorted(unknown,conf[k],side='left')
    hi=np.searchsorted(unknown,conf[k],side='right')
    rank=(lo+hi)/(2*len(unknown))
    return dict(oscr=float(np.mean(rank*correct[k])),auroc=float(rank.mean()),
                unknown_far=float(accept[~k].mean()),known_accept=float(accept[k].mean()),
                correct_known_accept=float((accept[k]&correct[k]).mean()),
                accepted_by_class=np.bincount(y[accept],minlength=12).tolist(),
                correct_known_accepted_by_class=np.bincount(y[accept&correct],minlength=12).tolist())


def main():
    receipt=json.loads((ROOT/'PRIVATE_READBACK.json').read_text())
    assert all(receipt[k] for k in ('verified','raw_readback_verified','owner_only'))
    assert sha(ROOT/'audit.json')==receipt['audit_sha256']
    audit=json.loads((ROOT/'audit.json').read_text())
    assert len(audit['folds'])==24
    for cell,record in audit['folds'].items():
        for n,digest in record.items():
            assert sha(ROOT/cell/n)==digest
    with np.load(IDS) as data:
        ids,people,labels=(data[k] for k in ('ids','users','labels'))
    (ROOT/'score_once.lock').touch(exist_ok=False)
    rows=[]
    for case in range(2,6):
        for h in range(1,7):
            d=ROOT/f'case{case}_held{h}'
            y=labels[people==h]
            with np.load(d/'production.npz') as p, np.load(d/'controls.npz') as c:
                np.testing.assert_array_equal(p['test'],ids[people==h])
                known=p['known']
                k=np.isin(y,known)
                pred=p['pred']
                scores=np.column_stack((p['scores'],c['scores']))
                cutoffs=np.r_[p['thresholds'],c['thresholds']]
                row=dict(case=case,held=h,known_ids=known.tolist(),class_support=np.bincount(y,minlength=12).tolist(),
                         train_count=len(p['train']),warm_count=len(p['warm']),calibration_count=len(p['calibration']),
                         known_count=int(k.sum()),unknown_count=int((~k).sum()),known_top1=float((pred[k]==y[k]).mean()))
                row['arms']={a:metrics(scores[:,j],cutoffs[j],pred,y,known) for j,a in enumerate(ARMS)}
                rows.append(row)
    means=summarize(rows)
    cases={c:summarize([r for r in rows if r['case']==c]) for c in range(2,6)}
    people_means={h:summarize([r for r in rows if r['held']==h]) for h in range(1,7)}
    user_delta=[effect(v,'oscr') for v in people_means.values()]
    case_delta=[effect(v,'oscr') for v in cases.values()]
    criteria=dict(mean_oscr_vs_native=effect(means,'oscr')>=1-1e-9,
                  mean_oscr_vs_distance=effect(means,'oscr','distance')>1e-9,
                  positive_people=sum(x>1e-9 for x in user_delta)>=4,
                  positive_cases=sum(x>1e-9 for x in case_delta)>=3,
                  lower_false_acceptance=effect(means,'unknown_far') < -1e-9,
                  correct_known_cost=effect(means,'correct_known_accept')>=-1-1e-9)
    write(ROOT/'SUMMARY.json',dict(rows=rows,mean=means,by_case=cases,by_person=people_means,
         person_delta_pp=user_delta,case_delta_pp=case_delta,criteria=criteria,passed=all(criteria.values()),
         mean_native_known_top1=float(np.mean([r['known_top1'] for r in rows])),
         worst_person_oscr={a:min(v[a]['oscr'] for v in people_means.values()) for a in ARMS}))


if __name__=='__main__': main()
