"""Independent queue-order check and joint review-budget release."""
import hashlib
import tarfile
import numpy as np
from coverage import COVER,FINAL
from review import ARMS,ARCHIVE,IDS,HERE,ROOT,sha,read,write


def verify_archives():
    receipt=read(ROOT/'PRIVATE_READBACK.json')
    a=read(ROOT/'freeze.json'); b=read(ROOT/'coverage_freeze.json')
    assert receipt['owner_only'] and receipt['raw_readback_verified'] and receipt['sha256']==sha(FINAL)
    for bundle,checks in [(FINAL,{ARCHIVE.name:b['primary_archive'],'coverage.npz':b['choices'],
                                    'coverage_freeze.json':sha(ROOT/'coverage_freeze.json')}),
                          (ARCHIVE,{**a['files'],'freeze.json':sha(ROOT/'freeze.json')})]:
        with tarfile.open(bundle) as tar:
            for key,digest in checks.items():
                assert sha(ROOT/key)==digest==hashlib.sha256(tar.extractfile(key).read()).hexdigest()
    for name,d in [('COVERAGE.md',b['protocol']),('coverage.py',b['code']),
                   ('PROTOCOL.md',a['protocol']),('review.py',a['code'])]:
        assert sha(HERE/name)==d
    assert sha(IDS)==a['inputs']['ids']


def check_order(case,h,f):
    raw=f['logits']; prob=np.exp(raw-raw.max(1,keepdims=True));prob/=prob.sum(1,keepdims=True)
    d=f['dist']; k=np.searchsorted(f['base'],f['pred'])
    witness=np.array([v[i]-np.min(np.delete(v,i)) for i,v in zip(k,d.astype('d'))])
    a,b,c,g=f['score']
    for v,ref in zip([a,b,c,g],[-f['margin'],1-prob.max(1),witness,1-(prob**2).sum(1)]):
        np.testing.assert_allclose(v,ref,atol=1e-12,rtol=1e-12)
    def rank(v):
        sorted_v=np.sort(v)
        return np.searchsorted(sorted_v,v)+np.searchsorted(sorted_v,v,side='right')
    ties=[hashlib.sha256(f'20261128/{case}/{h}/{i}'.encode()).digest() for i in f['ids']]
    for order,v in zip(f['order'],[np.zeros(len(a)),a,b,c,g,rank(a)+rank(b),rank(a)+rank(b)+rank(c)]):
        ordered=sorted(range(len(ties)),key=lambda j:(-v[j],ties[j]))
        np.testing.assert_array_equal(order,ordered)


def group_summary(rows):
    def person(h,arm,key,field):
        return float(np.mean([r[field][arm][key] for r in rows if r['person']==h]))
    def compare(primary,alt,metric,field):
        delta=[person(h,primary,metric,field)-person(h,alt,metric,field) for h in range(1,7)]
        return dict(mean=float(np.mean(delta)),wins=sum(i>1e-12 for i in delta),worst=min(delta),paired=delta)
    precision={a:float(np.mean([person(h,a,'precision','rank') for h in range(1,7)])) for a in (*ARMS,'random_expected')}
    diffs={a:compare('three',a,'precision','rank') for a in precision if a!='three'}
    both=sum(min(diffs['margin']['paired'][i],diffs['softmax']['paired'][i])>1e-12 for i in range(6))
    practical=diffs['random_expected']['mean']>=.05 and min(diffs[k]['mean'] for k in ('margin','softmax'))>=.03 and both>=4
    added=diffs['two']['mean']>=.02 and diffs['two']['wins']>=4
    coverage={k:{field:float(np.mean([person(h,k,field,'coverage') for h in range(1,7)]))
                   for field in ('modes','unknown_types','found')} for k in COVER}
    cd={k:compare('echo',k,'modes','coverage') for k in COVER if k!='echo'}
    cp=cd['risk']['mean']>=1 and cd['risk']['wins']>=4 and min(cd[a]['mean'] for a in ('round_robin','probability'))>1e-12 and coverage['echo']['found']>=coverage['risk']['found']-1
    return dict(precision=precision,differences=diffs,wins_vs_both=both,practical=practical,added=added,
                coverage=coverage,coverage_differences=cd,coverage_pass=cp)


def main():
    verify_archives()
    names=[(c,h,f'case{c}_held{h}') for c in range(2,6) for h in range(1,7)]
    for c,h,name in names:
        with np.load(ROOT/(name+'.npz')) as f:check_order(c,h,f)
    (ROOT/'score_once.lock').touch(exist_ok=False)
    with np.load(IDS) as f:
        label=dict(zip(f['ids'],f['labels'])); people=dict(zip(f['ids'],f['users']))
    rows=[]
    with np.load(ROOT/'coverage.npz') as cov:
        for c,h,name in names:
            with np.load(ROOT/(name+'.npz')) as f:
                ids=f['ids']; pred=f['pred']; y=np.array([label[i] for i in ids])
                assert all(people[i]==h for i in ids)
                wrong=(pred!=y);unknown=(~np.isin(y,f['base']))&(y!=11);idle=y==11
                count=int(wrong.sum());budget=max(1,len(ids)//10)
                def stats(sel):
                    found=int(wrong[sel].sum())
                    hit=sel[wrong[sel]]
                    return dict(found=found,wrong_known=int(((~unknown[hit])&(~idle[hit])).sum()),
                                wrong_unknown=int(unknown[hit].sum()),wrong_idle=int(idle[hit].sum()),
                                precision=found/len(sel),fraction_all=found/count if count else None,
                                modes=len(set(zip(y[hit],pred[hit]))),unknown_types=len(set(y[hit][unknown[hit]])))
                ranks={a:stats(order[:budget]) for a,order in zip(ARMS,f['order'])}
                ranks['random_expected']=dict(precision=count/len(ids),found=budget*count/len(ids))
                coverage={a:stats(order) for a,order in zip(COVER,cov[name])}
                rows.append(dict(case=c,person=h,queue=len(ids),budget=budget,errors=count,
                          total=int(f['total']),available=stats(np.arange(len(ids))),rank=ranks,coverage=coverage))
    write(ROOT/'SUMMARY.json',dict(rows=rows,primary=group_summary([r for r in rows if r['case']==2]),
          transport=group_summary([r for r in rows if r['case']>2])))


if __name__=='__main__':main()
