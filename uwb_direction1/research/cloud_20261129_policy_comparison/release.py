"""Audit the label-free predictions and randomization, then release finite-queue scores."""
import hashlib
import json
import math
import tarfile
import numpy as np
from comparison import ARMS,compare,count_limits,strata
from freeze import ROOT,HERE,RESULTS,IDS,ARCHIVE,read,write,sha,clock,pinned_inputs


def audit():
    tick=clock()
    pin=read(ROOT/'FREEZE.json')
    receipt=read(ROOT/'PRIVATE_READBACK.json')
    assert receipt['raw_readback_verified'] and receipt['sha256']==sha(ARCHIVE)
    pinned_inputs()
    for k,v in pin['parents'].items():
        assert sha(RESULTS/k/'FREEZE.json')==v
    for k,v in pin['code'].items():
        assert sha(HERE/k)==v
    with tarfile.open(ARCHIVE) as tar:
        assert set(tar.getnames())==set(pin['members'])|{'FREEZE.json'}
        assert json.load(tar.extractfile('FREEZE.json'))==pin
        for k,v in pin['members'].items():
            assert sha(ROOT/k)==v==hashlib.sha256(tar.extractfile(k).read()).hexdigest()
    # Compare floating-point tail search with exact integer combinatorics.
    for N in range(1,13):
        for n in range(1,N+1):
            for S in (1,2):
                low,high=count_limits(N,n,S)
                for k in range(n+1):
                    accepted=[]
                    for total in range(N+1):
                        ways=[math.comb(total,i)*math.comb(N-total,n-i) for i in range(n+1)]
                        if min(sum(ways[:k+1]),sum(ways[k:]))*80*S>=math.comb(N,n):
                            accepted.append(total)
                    assert (low[k],high[k])==(min(accepted),max(accepted))
    # Exhaust all possible draws from two small strata, and compare the design variance.
    from itertools import combinations,product
    parts=[np.array([-1,0,0,1,1]),np.array([0,-1,1,1])]
    gains=[list(combinations(block,2)) for block in parts]
    samples=list(product(*gains))
    N=sum(map(len,parts))
    estimates,lo,hi=compare(N,N,list(map(len,parts)),[np.array(p) for p in zip(*samples)])
    truth=sum(v.sum() for v in parts)/N
    var=sum((len(v)/N)**2*(1/2-1/len(v))*v.var(ddof=1) for v in parts)
    np.testing.assert_allclose([estimates.mean(),estimates.var()],[truth,var])
    assert ((lo<=truth)&(truth<=hi)).mean()>=.95
    for c in range(2,6):
        for h in range(1,7):
            with np.load(ROOT/f'case{c}_held{h}.npz') as f:
                for j,arm in enumerate(ARMS):
                    rng=np.random.Generator(np.random.PCG64([20261129,c,h,j]))
                    for s,(pool,n) in enumerate(strata(arm,f['ids'],f['native']!=f['challenger'],f['gap'])):
                        np.testing.assert_equal(f[f'{arm}_pool{s}'],pool)
                        draws=f[f'{arm}_draw{s}']
                        assert draws.shape==(2048,n) and np.isin(draws,pool).all()
                        assert np.all(np.diff(np.sort(draws,axis=1),axis=1)>0)
                        np.testing.assert_equal(draws,np.stack([rng.choice(pool,n,replace=False) for _ in range(2048)]))
    return (clock()-tick).tolist()


def evaluate(f,y):
    native,alt=f['native'],f['challenger']
    wanted=np.where((y!=11)&np.isin(y,f['base']),y,-1)
    gain=(native!=wanted).astype(int)-(alt!=wanted).astype(int)
    changed=native!=alt
    N,M=len(y),int(sum(changed))
    assert (gain[~changed]==0).all()
    answer=int(np.sign(gain.sum()))
    stats={}
    for arm in ARMS:
        groups=strata(arm,f['ids'],changed,f['gap'])
        reviewed=[gain[f[f'{arm}_draw{s}']] for s in range(len(groups))]
        sizes=[len(pool) for pool,n in groups]
        est,lo,hi=compare(N,M,sizes,reviewed)
        direction=np.where(lo>0,1,np.where(hi<0,-1,0))
        correct=(direction==answer)&(direction!=0)
        wrong=(direction!=answer)&(direction!=0)
        var=sum((len(pool)/N)**2*(1/n-1/len(pool))*gain[pool].var(ddof=1) for pool,n in groups if n<len(pool))
        stats[arm]=dict(rmse=float(np.sqrt(var)),mae=float(np.abs(est-gain.mean()).mean()),
                        coverage=float(np.mean((lo<=gain.mean())&(gain.mean()<=hi))),
                        width=float(np.mean(hi-lo)),correct=float(np.mean(correct)),wrong=float(np.mean(wrong)),
                        inconclusive=float(np.mean(direction==0)),labels=sum(n for pool,n in groups))
    return dict(n=N,changes=M,positive=int(sum(gain>0)),negative=int(sum(gain<0)),
                silent_native=int(sum(native<0)),silent_challenger=int(sum(alt<0)),
                native_errors=int(sum(native!=wanted)),challenger_errors=int(sum(alt!=wanted)),
                support=np.bincount(y,minlength=12).tolist(),gain=float(gain.mean()),stats=stats)


def group(rows,cases):
    persons=[]
    for h in range(1,7):
        cells=[rows[f'case{c}_held{h}']['stats'] for c in cases]
        persons.append({a:{k:float(np.mean([r[a][k] for r in cells])) for k in cells[0][a]} for a in ARMS})
    means={a:{k:float(np.mean([r[a][k] for r in persons])) for k in persons[0][a]} for a in ARMS}
    pairs={}
    for a,b in [('changed','all'),('ambiguous','changed'),('ambiguous','proportional')]:
        delta=np.array([r[a]['correct']-r[b]['correct'] for r in persons])
        pairs[a+'_'+b]={'mean':float(delta.mean()),'wins':int(sum(delta>0))}
    maximum={a:max(rows[f'case{c}_held{h}']['stats'][a]['wrong'] for c in cases for h in range(1,7)) for a in ARMS}
    return dict(persons=persons,means=means,pairs=pairs,max_wrong=maximum)


if __name__=='__main__':
    audit_cost=audit()
    (ROOT/'score_once.lock').touch(exist_ok=False)
    tick=clock()
    with np.load(IDS) as m:
        labels=dict(zip(m['ids'],m['labels']))
    rows={}
    for c in range(2,6):
        for h in range(1,7):
            name=f'case{c}_held{h}'
            with np.load(ROOT/(name+'.npz')) as f:
                rows[name]=evaluate(f,np.array([labels[i] for i in f['ids']]))
    groups=[group(rows,[2]),group(rows,[3,4,5])]
    def passes(pair,arm,cut):
        return all(g['pairs'][pair]['mean']>=cut and g['pairs'][pair]['wins']>=4 and g['max_wrong'][arm]<=.05 for g in groups)
    principal=passes('changed_all','changed',.20)
    mechanism=passes('ambiguous_changed','ambiguous',.05) and all(g['pairs']['ambiguous_proportional']['mean']>0 for g in groups)
    write(ROOT/'SUMMARY.json',dict(rows=rows,primary=groups[0],transfer=groups[1],changed_gate=principal,
          ambiguity_gate=mechanism,audit_wall_cpu=audit_cost,score_wall_cpu=(clock()-tick).tolist()))
