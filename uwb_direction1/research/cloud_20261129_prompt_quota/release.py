"""Single intent join after freeze. Direct proposal matching precedes modeled human response."""
import resource
import numpy as np
from campaign import ROOT,HERE,IDS,OLD,clock,read,write,sha
from quota import ARMS

ORDERS=('hash','reverse','native_bursts')
METRICS=('correct_per_issued','prompts_per_issued','original_correct_at_risk','net_correct_per_issued',
         'unknown_active_prompts_per_issued','idle_prompts_per_issued','precision')
DISPATCH=('known_correct','known_wrong','unknown_false','idle_false')


def clean(x):
    if isinstance(x,np.ndarray):return clean(x.tolist())
    if isinstance(x,list):return [clean(i) for i in x]
    if isinstance(x,float) and not np.isfinite(x):return None
    return x


def avg(x,axis):
    k=np.isfinite(x).sum(axis)
    return np.divide(np.nansum(x,axis),k,out=np.full(k.shape,np.nan),where=k>0)


def evaluate(y,active,native,proposal,classes,prompt):
    issued=int(active.sum())
    correct=(proposal==y[active])&prompt
    orig=(native[active]==y[active])&prompt
    known=np.isin(y,classes)&(y!=11)
    unknown=~np.isin(y,classes)&(y!=11)
    idle=y==11
    n=prompt.sum()
    counts=[int(x) for x in (issued,n,correct.sum(),orig.sum(),(unknown[active]&prompt).sum(),(idle[active]&prompt).sum())]
    _,n,hits,loss,unk,idle_n=counts
    rates=[hits/issued,n/issued,loss/issued,(hits-loss)/issued,unk/issued,idle_n/issued,hits/n if n else np.nan]
    pred=np.full(len(y),-1)
    pred[active]=np.where(prompt,proposal,native[active])
    chosen=np.zeros(len(y),bool)
    chosen[active]=prompt
    modeled=[]
    for false_yes in [0.,.1]:
        issue_prob=np.where(chosen,np.where(pred==y,1.,false_yes),active)
        modeled.append([(issue_prob[known]*(pred[known]==y[known])).mean(),
                        (issue_prob[known]*(pred[known]!=y[known])).mean(),
                        issue_prob[unknown].mean(),issue_prob[idle].mean() if idle.any() else np.nan])
    return counts,rates,modeled


def release():
    resource.setrlimit(resource.RLIMIT_CPU,(300,300))
    tick=clock()
    fz=read(ROOT/'FREEZE.json')
    receipt=read(ROOT/'PRIVATE_READBACK.json')
    assert receipt['raw_readback_verified'] and receipt['sha256']==sha(ROOT/'prompt_quota_v1.tgz')
    for k,v in fz['files'].items():assert sha(ROOT/k)==v
    for k,v in fz['code'].items():assert sha(HERE/k)==v
    assert sha(IDS)==fz['ids'] and sha(OLD/'alternative.py')==fz['adapter']
    (ROOT/'score_once.lock').touch(exist_ok=False)
    with np.load(IDS) as m:labels=dict(zip(m['ids'],m['labels']))
    rates=np.zeros((6,4,3,len(ARMS),len(METRICS)))
    modeled=np.zeros((6,4,3,len(ARMS),2,4))
    details=[]
    for h in range(1,7):
        for case in range(2,6):
            with np.load(ROOT/f'case{case}_held{h}.npz') as f:
                y=np.array([labels[i] for i in f['all_ids']])
                active,native,proposal,classes,picks=[f[k] for k in ('active','native','proposal','classes','picks')]
                counts=[]
                for o in range(3):
                    by_arm=[]
                    for a in range(len(ARMS)):
                        n,r,d=evaluate(y,active,native,proposal,classes,picks[o,a])
                        by_arm.append(n)
                        rates[h-1,case-2,o,a]=r
                        modeled[h-1,case-2,o,a]=d
                    counts.append(by_arm)
                details.append(dict(h=h,case=case,support=np.bincount(y,minlength=12).tolist(),classes=classes.tolist(),
                                    orders_counts=counts))
    people=avg(rates,1)
    summary=avg(people,0)
    delta=people[:,:,[0],:]-people
    gain=avg(delta,0)
    wins=(delta[:,:,:,0]>1e-12).sum(0)
    write(ROOT/'SUMMARY.json',dict(arms=ARMS,orders=ORDERS,metrics=METRICS,
        count_fields=['issued','prompts','correct','original_correct','unknown_active_prompts','idle_prompts'],
        dispatch_metrics=DISPATCH,false_yes=[0,.1],details=details,per_person=clean(people),summary=clean(summary),
        per_case=clean(avg(rates,0)),dispatch=clean(avg(avg(modeled,1),0)),
        paired_gain=clean(gain),wins=wins.tolist(),
        practical=bool(gain[0,1,0]>=.005 and wins[0,1]>=4 and gain[0,1,1]<=.0025 and gain[0,1,2]<=.0025),
        incremental=bool(all(gain[0,a,0]>=.0025 and wins[0,a]>=4 for a in [3,4])),
        wall_cpu=(clock()-tick).tolist()))


if __name__=='__main__':release()
