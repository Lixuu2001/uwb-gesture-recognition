"""One held-person evaluation of the already selected menus."""
import resource
import warnings
import numpy as np
from campaign_menu import ROOT, HERE, IDS, clock, read, sha, write
from selector import ARMS, dispatch

METRICS=['hit','unknown_trigger','utility','wrong_command','disabled_known_trigger','idle_trigger',
         'hit_lower','hit_upper']


def observed_mean(x,axis):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        return np.nanmean(x,axis=axis)


def clean(value):
    if isinstance(value,np.ndarray):return clean(value.tolist())
    if isinstance(value,list):return [clean(item) for item in value]
    if isinstance(value,float) and not np.isfinite(value):return None
    return value


def menu_rates(y,native,base,unknown,menu):
    emitted=dispatch(native,menu)
    active=emitted>=0
    enabled=[k for k in menu if (y==k).any()]
    novel=[k for k in unknown if (y==k).any()]
    assert enabled and novel
    hits=[(emitted[y==k]==k).mean() for k in enabled]
    wrong=np.mean([((emitted[y==k]!=k)&active[y==k]).mean() for k in enabled])
    disabled=[k for k in base if k!=11 and k not in menu and (y==k).any()]
    def trigger(classes):
        return np.mean([active[y==k].mean() for k in classes]) if len(classes) else np.nan
    hit,false=np.mean(hits),trigger(novel)
    absent=3-len(hits)
    return [hit,false,(hit+1-false)/2,wrong,trigger(disabled),trigger([11] if (y==11).any() else []),
            sum(hits)/3,(sum(hits)+absent)/3]


def summarize(values):
    # Roles, cases, then people. Exclude unavailable optional diagnostic cells at each stage.
    return observed_mean(observed_mean(values,2),1)


def score():
    resource.setrlimit(resource.RLIMIT_CPU,(300,300))
    tick=clock()
    freeze=read(ROOT/'FREEZE.json')
    receipt=read(ROOT/'PRIVATE_READBACK.json')
    assert receipt['raw_readback_verified'] and receipt['sha256']==sha(ROOT/'menu_design_v1.tgz')
    for k,v in freeze['files'].items():assert sha(ROOT/k)==v
    for k,v in freeze['code'].items():assert sha(HERE/k)==v
    assert sha(IDS)==freeze['pins']['ids']
    (ROOT/'score_once.lock').touch(exist_ok=False)
    with np.load(IDS) as m:label=dict(zip(m['ids'],m['labels']))
    cells=[]
    cube=np.full((6,4,2,len(ARMS),len(METRICS)),np.nan)
    complete=np.zeros((6,4,2),dtype=bool)
    matches=np.zeros(len(ARMS)-1,int)
    for case in range(2,6):
        for h in range(1,7):
            with np.load(ROOT/f'case{case}_held{h}.npz') as f:
                y=np.array([label[i] for i in f['held']])
                native,menus,choices,base,novel=(f[k] for k in ('held_native','menus','chosen','base','novel'))
                support=np.bincount(y,minlength=12)
                counts=np.array([[(native[y==k]==v).sum() for v in [-1,*range(12)]] for k in range(12)])
                np.testing.assert_array_equal(support,counts.sum(axis=1))
                for role in range(2):
                    unknown=novel[1-role][novel[1-role]!=11]
                    per_menu=np.array([menu_rates(y,native,base,unknown,menu) for menu in menus])
                    idx=choices[role]
                    selected=np.vstack((observed_mean(per_menu,0),per_menu[idx]))
                    # Independently compute primary quantities from the native confusion table.
                    for menu,row in zip(menus,per_menu):
                        enabled=menu[support[menu]>0]
                        novel_present=unknown[support[unknown]>0]
                        hit=np.mean(counts[enabled,enabled+1]/support[enabled])
                        false=np.mean(counts[np.ix_(novel_present,menu+1)].sum(1)/support[novel_present])
                        np.testing.assert_allclose([hit,false,(hit+1-false)/2],row[:3])
                    cube[h-1,case-2,role]=selected
                    complete[h-1,case-2,role]=(support[np.r_[np.unique(menus),unknown]]>0).all()
                    matches+=idx==idx[-1]
                    cells.append(dict(case=case,held=h,role=role,unknown=unknown.tolist(),support=support.tolist(),
                        menus=menus.tolist(),missing_requested=[m[support[m]==0].tolist() for m in menus],
                        missing_unknown=unknown[support[unknown]==0].tolist(),chosen_indices=idx.tolist(),
                        chosen_menus=menus[idx].tolist(),training_side_rates=f['rates'][role].tolist(),
                        per_menu_metrics=clean(per_menu),compared=clean(selected),confusion=counts.tolist()))
    p=summarize(cube)
    all_metrics=observed_mean(p,0)
    sens=summarize(np.where(complete[:,:,:,None,None],cube,np.nan))
    gain=p[:,[-1],2]-p[:,:,2]
    wins=(gain>1e-12).sum(axis=0)
    gain=gain.mean(axis=0)
    hit_delta=all_metrics[-1,0]-all_metrics[:,0]
    unknown_reduction=all_metrics[:,1]-all_metrics[-1,1]
    write(ROOT/'SUMMARY.json',dict(arms=ARMS,metrics=METRICS,overall=clean(all_metrics),people=clean(p),
        utility_gain=gain.tolist(),wins=wins.tolist(),hit_delta=hit_delta.tolist(),unknown_reduction=unknown_reduction.tolist(),
        complete_cells=complete.sum(axis=(1,2)).tolist(),complete_only=clean(observed_mean(sens,0)),
        same_menu_as_combined=matches.tolist(),worst_person_utility=p[:,:,2].min(axis=0).tolist(),cells=cells,
        practical=bool(gain[0]>=.03 and wins[0]>=4 and hit_delta[0]>=-.02),
        incremental_recall=bool(unknown_reduction[1]>=.05 and hit_delta[1]>=-.03 and gain[1]>=.01 and wins[1]>=4),
        incremental_background=bool(gain[2]>=.01 and wins[2]>=4),wall_cpu=(clock()-tick).tolist()))


if __name__=='__main__':score()
