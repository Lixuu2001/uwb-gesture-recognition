"""Independently reconstruct rule selection, frozen predictions and held-person metrics."""
import argparse
from itertools import combinations
import json
import numpy as np
from rules import ROOT, ARMS, PAIRS, sha, write


def audit():
    dest=ROOT/'production'
    hashes={p.name:sha(p) for p in dest.glob('*.npz')}
    assert len(hashes)==5 and all(sha(ROOT/'replay'/n)==h for n,h in hashes.items())
    with np.load(dest/'inputs.npz') as b:
        ids,u,y,x=[b[k] for k in ('ids','people','labels','energy')]
        for p in range(3,7):
            tr,te=u!=p,u==p
            with np.load(dest/f'fold{p}.npz') as s:
                np.testing.assert_array_equal(s['test'],ids[te])
                np.testing.assert_array_equal(s['train'],ids[tr])
                np.testing.assert_array_equal(s['threshold'],np.median(x[tr],axis=0))
                v=x>s['threshold']
                for arm in ARMS:
                    data=v[te].astype(float)
                    if arm!='singles':
                        # Matrix products count coincidences without constructing a clip-by-pair training bank.
                        tally=[]
                        for user in np.unique(u[tr]):
                            counts=[]
                            for g in s['classes']:
                                m=v[(u==user)&(y==g)].astype(int)
                                counts.append((m.T @ m)[PAIRS[:,0],PAIRS[:,1]])
                            tally.append(counts)
                        hits=np.asarray(tally)
                        np.testing.assert_array_equal(hits,s['training_hits'])
                        if arm=='pooled':
                            hits=hits.sum(0,keepdims=True)
                        people_n=tr.sum()//len(hits)
                        eligible=(hits.sum(1)*100>=5*people_n)&(hits.sum(1)*100<=95*people_n)
                        eligible=np.flatnonzero(eligible.all(0))
                        for j in range(len(s['classes'])):
                            advantage=((len(s['classes'])-1)*hits[:,j]-np.delete(hits,j,axis=1).sum(1)).min(0)
                            expected=sorted(eligible,key=lambda i:(-advantage[i],i))[:2]
                            np.testing.assert_array_equal(expected,s[arm][j])
                        a,b=PAIRS[s[arm].ravel()].T
                        data=np.column_stack((data,data[:,a]*data[:,b]))
                    w=s[arm+'_coef']/s[arm+'_sd'][:,None]
                    pred=data@w + (s[arm+'_bias']-s[arm+'_mean']@w)
                    np.testing.assert_allclose(pred,s[arm+'_scores'],rtol=1e-10,atol=1e-10)
    write(ROOT/'audit.json',dict(hashes=hashes,folds=4,checked_pairs=len(PAIRS),checked_readouts=12))


def release():
    proof=json.loads((ROOT/'PRIVATE_READBACK.json').read_text())
    assert all(proof[k] for k in ('verified','owner_only','raw_readback_verified'))
    assert proof['audit_sha256']==sha(ROOT/'audit.json')
    for k,d in json.loads((ROOT/'audit.json').read_text())['hashes'].items():
        assert sha(ROOT/'production'/k)==d
    (ROOT/'release.lock').touch(exist_ok=False)
    rows=[]
    sets={a:[] for a in ARMS[:2]}
    with np.load(ROOT/'production/inputs.npz') as b:
        for p in range(3,7):
            take=b['people']==p
            y=b['labels'][take]
            row=dict(person=p,support=np.bincount(y,minlength=12).tolist())
            with np.load(ROOT/'production'/f'fold{p}.npz') as s:
                v=b['energy'][take]>s['threshold']
                for a in ARMS:
                    pred=s['classes'][s[a+'_scores'][:,s['classes']].argmax(1)]
                    row[a]=dict(accuracy=float(np.mean(y==pred)),correct=int((y==pred).sum()))
                    if a in sets:
                        chosen=PAIRS[s[a]]
                        mask=v[:,chosen[:,:,0]] & v[:,chosen[:,:,1]]
                        row[a]['held_firing_rate']=mask.mean(0).tolist()
                        sets[a].append({(int(g),int(i),int(j)) for g,pairs in zip(s['classes'],chosen) for i,j in pairs})
            rows.append(row)
    acc=np.array([[r[a]['accuracy'] for a in ARMS] for r in rows])
    jaccard={a:[len(i&j)/len(i|j) for i,j in combinations(group,2)] for a,group in sets.items()}
    diff=100*(acc[:,0,None]-acc[:,1:])
    passed=(diff.mean(0)>=1-1e-10).all() and ((diff>1e-10).sum(0)>=3).all() and np.mean(jaccard['robust'])>=.1
    result=dict(arms=ARMS,rows=rows,mean=acc.mean(0).tolist(),jaccard=jaccard,pp=diff.tolist(),passed=bool(passed))
    write(ROOT/'SOURCE_CHECK.json',result)
    print(acc,acc.mean(0),jaccard,bool(passed))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=('audit','release'))
    args=parser.parse_args()
    (audit if args.phase=='audit' else release)()
