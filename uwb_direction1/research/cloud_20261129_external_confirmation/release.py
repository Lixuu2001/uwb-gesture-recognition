"""Join group-held intents only after frozen decisions and private archive readback."""
import resource
import numpy as np
from features import HERE, ROOT, read, save, sha, clock
from transfer import OLD

ARMS=('candidate','runner','issued','exemplar','uncertainty_runner')
POLICIES=('native','substitute','suppress','confirm_perfect','confirm_false_yes_10pct')


def dispatch_rates(y,native,alternative,prompt):
    known=y>=0
    issued=native>=0
    vals=[]
    for arm in POLICIES:
        if arm=='native':
            choice=native
            probability=issued.astype(float)
        else:
            choice=np.where(prompt,alternative,native)
            if arm=='substitute':accept=np.ones(len(y))
            elif arm=='suppress':accept=np.zeros(len(y))
            else:accept=np.where(alternative==y,1.,.1 if arm.endswith('10pct') else 0.)
            probability=np.where(prompt,accept,issued.astype(float))
        correct=probability*(choice==y)
        wrong=probability*(choice!=y)
        vals.append([correct[known].mean(),wrong[known].mean(),probability[~known].mean()])
    return np.array(vals)


def checked_mean(a,axis):
    # A group with no prompts has an undefined conditional precision.
    valid=np.isfinite(a)
    n=valid.sum(axis)
    return np.divide(np.nansum(a,axis=axis),n,out=np.full(n.shape,np.nan),where=n>0)


def finite(a):
    if isinstance(a,np.ndarray):return finite(a.tolist())
    if isinstance(a,list):return [finite(x) for x in a]
    return None if isinstance(a,float) and not np.isfinite(a) else a


def release():
    resource.setrlimit(resource.RLIMIT_CPU,(900,900))
    t=clock()
    freeze=read('FREEZE.json')
    receipt=read('PRIVATE_READBACK.json')
    assert receipt['raw_readback_verified'] and receipt['sha256']==sha(ROOT/'external_confirmation_v1.tgz')
    assert sha(OLD/'alternative.py')==freeze['original_rule_sha256']
    for n,h in freeze['code'].items():assert sha(HERE/n)==h
    for n,h in freeze['files'].items():assert sha(ROOT/n)==h
    (ROOT/'score_once.lock').touch(exist_ok=False)
    rows=read('index.json')
    by_id={r['id']:r for r in rows}
    details=[]
    precisions=np.full((6,2,len(ARMS)),np.nan)
    yields=np.zeros_like(precisions)
    dispatch=np.empty((6,2,len(POLICIES),3))
    loads=np.empty((6,2))
    for h in range(6):
        for role in range(2):
            with np.load(ROOT/f'group{h}_vocab{role}.npz') as f:
                records=[by_id[v] for v in f['query_ids']]
                assert all(r['group']==str(f['group']) for r in records)
                mapping={k:i for i,k in enumerate(f['known'])}
                y=np.array([mapping.get(r['gesture'],-1) for r in records])
                assert np.all(np.bincount(y[y>=0],minlength=7)==15) and (y<0).sum()==105
                native,alt,runner,example,uncertain=[f[k] for k in ('native','candidate','runner','exemplar','uncertain')]
                prompted=alt>=0
                accepted=int((native>=0).sum())
                n=int(prompted.sum())
                counts=np.array([((v==y)&m).sum() for v,m in
                    [(alt,prompted),(runner,prompted),(native,prompted),(example,prompted),(runner,uncertain)]])
                if n:precisions[h,role]=counts/n
                yields[h,role]=counts/accepted if accepted else np.nan
                loads[h,role]=n/accepted if accepted else np.nan
                dispatch[h,role]=dispatch_rates(y,native,alt,prompted)
                best=f['logits'].argmax(axis=1)
                known=y>=0
                details.append(dict(group=str(f['group']),vocab=role,classes=f['known'].tolist(),
                    support={k:sum(r['gesture']==k for r in records) for k in sorted({r['gesture'] for r in records})},
                    accepted=accepted,known_accepted=int((known&(native>=0)).sum()),prompts=n,
                    unknown_prompted=int((~known&prompted).sum()),correct_proposals=counts.tolist(),
                    class_known_correct=[float((native[y==c]==c).mean()) for c in range(7)],
                    native_closed_known=float((best[known]==y[known]).mean()),host_threshold=float(f['threshold']),
                    prompt_threshold=float(f['prompt_cut']),dispatch_rates=dispatch[h,role].tolist()))
    delta=precisions[:,:,[0]]-precisions
    direct_gain=checked_mean(delta,0)
    wins=(delta>1e-12).sum(0)
    per_role_dispatch=dispatch.mean(0)
    change=per_role_dispatch[:,3,:]-per_role_dispatch[:,0,:]
    role_direct=(direct_gain[:,1]>=.05)&(wins[:,1]>=4)&(loads.mean(0)<=.15)&np.isfinite(precisions[:,:,0]).all(0)
    role_specific=(direct_gain[:,3]>=.02)&(wins[:,3]>=4)&np.isfinite(precisions[:,:,0]).all(0)
    role_utility=(change[:,0]>=.01)&(change[:,1]<=1e-12)&(change[:,2]<=1e-12)
    save('SUMMARY.json',dict(arms=ARMS,policies=POLICIES,dispatch_metrics=['known_correct','known_wrong','unknown_false'],
          cells=details,precisions=finite(precisions),correct_per_accepted=finite(yields),prompt_load=finite(loads),
          role_precision=finite(checked_mean(precisions,0)),role_yield=finite(checked_mean(yields,0)),
          role_gain=finite(direct_gain),role_wins=wins.tolist(),role_dispatch=per_role_dispatch.tolist(),
          direct_per_role=role_direct.tolist(),specific_per_role=role_specific.tolist(),utility_per_role=role_utility.tolist(),
          direct=bool(role_direct.all()),specific=bool(role_specific.all()),utility=bool(role_utility.all()),
          wall_cpu=(clock()-t).tolist()))


if __name__=='__main__':release()
