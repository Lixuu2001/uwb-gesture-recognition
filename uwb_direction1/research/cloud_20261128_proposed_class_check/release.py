"""Audit the matched gates without labels, then release user-level results once."""
import hashlib
import tarfile
import numpy as np
from produce import ARMS,ARCHIVE,HERE,IDS,ROOT,read,sha,write,clock


def audit():
    receipt=read(ROOT/'PRIVATE_READBACK.json')
    manifest=read(ROOT/'freeze.json')
    assert receipt['raw_readback_verified'] and receipt['owner_only'] and sha(ARCHIVE)==receipt['sha256']
    assert sha(IDS)==manifest['inputs']['ids']
    assert all(sha(HERE/key)==v for key,v in manifest['code'].items())
    files=dict(manifest['files'],**{'freeze.json':sha(ROOT/'freeze.json')})
    with tarfile.open(ARCHIVE) as archive:
        assert set(archive.getnames())==set(files)
        for name,expected in files.items():
            assert hashlib.sha256(archive.extractfile(name).read()).hexdigest()==expected==sha(ROOT/name)
    diff=0
    for case in range(2,6):
        for h in range(1,7):
            with np.load(ROOT/f'case{case}_held{h}.npz') as f:
                n=len(f['cal_ids'])
                same=f['host']==f['near']
                x=f['components']
                np.testing.assert_allclose(x[same,0],x[same,1],rtol=1e-5,atol=1e-6)
                eligible=f['eligible']; ref=x[:n][eligible[:n]]
                center=np.array([np.median(r) for r in ref.T])
                scale=np.array([max(np.percentile(r,75)-np.percentile(r,25),1e-8) for r in ref.T])
                np.testing.assert_array_equal(center,f['center'])
                np.testing.assert_array_equal(scale,f['scale'])
                r,p,d=((x-center)/scale).T
                for i,a in enumerate([r+d,p+d,d,p,r]):
                    val=a[:n][eligible[:n]]
                    cutoff=sorted(val)[len(val)//20]
                    np.testing.assert_allclose(cutoff,f['cutoffs'][i],atol=1e-12)
                    assert np.mean(val>=cutoff)>=.95
                    np.testing.assert_array_equal(eligible[n:]&(a[n:]>=cutoff),f['accepted'][:,i])
                diff+=int((~same[n:] & eligible[n:]).sum())
    return diff


def cell(case,h,f,y):
    n=len(f['cal_ids']); near=f['near'][n:];eligible=f['eligible'][n:]
    known=np.isin(y,f['classes'])&(y!=11);unknown=~np.isin(y,f['classes'])&(y!=11);idle=y==11
    masks=np.column_stack((eligible,f['accepted']))
    arms={}
    for a,accept in zip(ARMS,masks.T):
        correct=int((accept&known&(near==y)).sum())
        wrong=int((accept&known&(near!=y)).sum())
        false=int((accept&unknown).sum()); idle_false=int((accept&idle).sum())
        arms[a]=dict(correct=correct,wrong=wrong,false=false,idle_false=idle_false,
                     correct_rate=correct/int(known.sum()),wrong_rate=wrong/int(known.sum()),
                     far=false/int(unknown.sum()),idle_far=idle_false/int(idle.sum()) if idle.any() else None)
    delta=f['accepted'][:,0]!=f['accepted'][:,1]
    return dict(case=case,h=h,known=int(known.sum()),unknown=int(unknown.sum()),idle=int(idle.sum()),
                eligible=int(eligible.sum()),changed_head=int(((f['host'][n:]!=near)&eligible).sum()),
                changed_decisions=int(delta.sum()),class_support=np.bincount(y,minlength=12).tolist(),arms=arms)


def summary(rows):
    def people(a,k):
        return [float(np.mean([r['arms'][a][k] for r in rows if r['h']==h])) for h in range(1,7)]
    keys=('correct_rate','wrong_rate','far')
    rates={a:{k:float(np.mean(people(a,k))) for k in keys} for a in ARMS}
    paired={}
    for a in ARMS:
        if a=='proposed_plus_distance':continue
        paired[a]={}
        for k in keys:
            v=np.subtract(people('proposed_plus_distance',k),people(a,k))
            paired[a][k]=dict(paired=v.tolist(),mean=float(v.mean()),
                              wins=int((v < -1e-12).sum()) if k=='far' else int((v>1e-12).sum()) if k=='correct_rate' else int((v < -1e-12).sum()),
                              worst=float(max(v)) if k!='correct_rate' else float(min(v)))
    comp=[paired[a] for a in ('host_plus_distance','distance')]
    wins=sum(max(a['far']['paired'][h] for a in comp)<-1e-12 for h in range(6))
    gate=all(a['far']['mean']<=-.02 and a['correct_rate']['mean']>=-.01 for a in comp) and wins>=4
    return dict(rates=rates,comparison=paired,wins_over_both=wins,gate=gate)


def main():
    tick=clock()
    changed=audit()
    (ROOT/'score_once.lock').touch(exist_ok=False)
    with np.load(IDS) as data:
        labels=dict(zip(data['ids'],data['labels']))
    rows=[]
    for case in range(2,6):
        for h in range(1,7):
            with np.load(ROOT/f'case{case}_held{h}.npz') as f:
                rows.append(cell(case,h,f,np.array([labels[i] for i in f['ids']])))
    assert sum(r['changed_head'] for r in rows)==changed
    write(ROOT/'SUMMARY.json',dict(rows=rows,primary=summary(rows[:6]),transport=summary(rows[6:]),
                                  wall_cpu=(clock()-tick).tolist()))


if __name__=='__main__':main()
