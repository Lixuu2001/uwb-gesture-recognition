"""Check frozen command traces and evaluate whole-recording event intervals once."""
import hashlib
import tarfile
import numpy as np
from rearm import ARCHIVE,ARMS,HERE,IDS,ROOT,TICKS,sha,read,write


def audit(f):
    raw=np.where((f['margin']>=0)&(f['top']!=11),f['top'],-1)
    np.testing.assert_array_equal(raw,f['cmd'])
    assert f['ids'].size==len(set(f['ids'].ravel()))
    assert np.isfinite(f['energy']).all() and np.isfinite(f['margin']).all()
    for c,energy,release in zip(raw,f['energy'],f['release']):
        proposals=[]
        for i in range(1,len(c)):
            if c[i]>=0 and c[i]==c[i-1] and (not proposals or TICKS[i]-TICKS[proposals[-1]]>15):
                proposals.append(i)
        for j,key in enumerate(ARMS):
            expected=np.full(len(c),-1,int)
            last=None
            for i in proposals:
                permitted=last is None or c[last]!=c[i] or key=='timer'
                if not permitted and key=='abstention':
                    absent=c[last+1:i+1]<0
                    permitted=np.any(absent[:-1]&absent[1:])
                if not permitted and key=='motion':
                    quiet=energy[TICKS[last]+1:TICKS[i]+1]<=f['cutoff']
                    permitted=len(quiet)>=5 and np.any(np.convolve(quiet.astype(int),np.ones(5,int),'valid')==5)
                if permitted:
                    expected[i]=c[i]
                    last=i
            np.testing.assert_array_equal(expected,release[j])


def compute(release,truth,base):
    known=np.isin(truth,base)&(truth!=11)
    repeat=known[:,0]&(truth[:,0]==truth[:,1])
    names=release.reshape(len(truth),2,18)
    correct=(names==truth[:,:,None]).sum(axis=2)*known
    emitted=(names>=0).sum(2)
    unknown=~np.isin(truth,base)
    idle=truth==11
    def freq(group):
        return float(emitted[group].sum()/(group.sum()*4.5/60)) if group.any() else None
    return dict(hits=int((correct>0).sum()),known=int(known.sum()),repeats=int(repeat.sum()),
        duplicates=int(np.maximum(correct-1,0).sum()),wrong_known=int((emitted-correct)[known].sum()),
        hit_rate=float((correct[known]>0).mean()),duplicates_per_100=float(100*np.maximum(correct-1,0).sum()/known.sum()),
        second_hit=float((correct[repeat,1]>0).mean()),both_hit=float((correct[repeat]>0).all(axis=1).mean()),
        negative_per_min=freq(~known),unknown_per_min=freq(unknown),idle_per_min=freq(idle),
        negative_minutes=float((~known).sum()*4.5/60),negative_commands=int(emitted[~known].sum()))


def main():
    receipt=read(ROOT/'PRIVATE_READBACK.json')
    freeze=read(ROOT/'freeze.json')
    assert receipt['owner_only'] and receipt['raw_readback_verified'] and receipt['sha256']==sha(ARCHIVE)
    assert freeze['protocol']==sha(HERE/'PROTOCOL.md') and freeze['worker']==sha(HERE/'rearm.py')
    assert sha(IDS)==freeze['inputs']['ids']
    with tarfile.open(ARCHIVE) as tar:
        for name,digest in {**freeze['file_hashes'],'freeze.json':sha(ROOT/'freeze.json')}.items():
            assert hashlib.sha256(tar.extractfile(name).read()).hexdigest()==digest==sha(ROOT/name)
    for h in range(1,7):
        with np.load(ROOT/f'fold{h}.npz') as f:audit(f)
    (ROOT/'release_once.lock').touch(exist_ok=False)
    with np.load(IDS) as m:
        labels=dict(zip(m['ids'],m['labels']))
        people=dict(zip(m['ids'],m['users']))
    rows=[]
    for h in range(1,7):
        with np.load(ROOT/f'fold{h}.npz') as f:
            assert all(people[i]==h for i in f['ids'].ravel())
            assert all(people[i] not in (h,h%6+1) for i in f['calibration_ids'])
            assert all(labels[i]==0 for i in f['ids'][:,0])
            truth=np.array([[labels[i] for i in pair] for pair in f['ids'][:,1:]])
            rows.append(dict(person=h,support=np.bincount(truth.ravel(),minlength=12).tolist(),
                arms={k:compute(f['release'][:,j],truth,f['base']) for j,k in enumerate(ARMS)}))
    metrics=['hit_rate','duplicates_per_100','second_hit','both_hit','negative_per_min','unknown_per_min','idle_per_min']
    means={k:{m:float(np.mean([r['arms'][k][m] for r in rows if r['arms'][k][m] is not None]))
              for m in metrics} for k in ARMS}
    cand,ref=means['motion'],means['timer']
    checks=dict(timer_reduction=ref['duplicates_per_100']-cand['duplicates_per_100']>=10,
                abstention_reduction=cand['duplicates_per_100']<means['abstention']['duplicates_per_100'],
                repeats=cand['second_hit']>=ref['second_hit']-.02,known=cand['hit_rate']>=ref['hit_rate']-.01,
                negatives=cand['negative_per_min']<=ref['negative_per_min'])
    write(ROOT/'SUMMARY.json',dict(rows=rows,means=means,checks=checks,passed=all(checks.values())))


if __name__=='__main__':main()
