"""Independent blinded policy audit followed by a single joined outcome release."""
import hashlib
import sys
import tarfile
import numpy as np
from prefix_worker import ARMS, HERE, DIR, TRAINED, IDS, sha, read, write, previous

ARCHIVE=DIR/'uwb_early_open_case2_v1.tgz'


def seal():
    files=[DIR/'campaign.json',DIR/'pilot.json']
    for h in range(1,7):
        with np.load(TRAINED/f'case2_held{h}/routing.npz') as f:
            ids=f['test']
            expected=f['decisions'][0,:,0]
        for cond in ('aligned','stream'):
            p=DIR/f'{cond}{h}.npz'
            if h==2 and cond=='stream':
                assert not p.exists()
                continue
            with np.load(p) as f:
                np.testing.assert_array_equal(f['ids'],ids)
                z,m=f['logits'],f['margin']
                cmd=f['base'][np.argmax(z,axis=2)]
                cmd[(cmd==11)|(m<0)]=-1
                k=np.argmax(z[:,1],axis=1)
                def direct(a):
                    odds=[]
                    for row,col in zip(a.astype('d'),k):
                        others=np.delete(row,col)
                        peak=others.max()
                        odds.append(row[col]-peak-np.log(np.exp(others-peak).sum()))
                    return np.array(odds)
                gain=direct(z[:,1])-direct(f['static'])
                np.testing.assert_allclose(gain,f['posture_gain'],atol=1e-12)
                end=90 if cond=='aligned' else 135
                keep=cmd[:,1]>=0
                agree=keep&(cmd[:,1]==cmd[:,0])
                for j,test in enumerate([None,None,keep,agree,agree&(gain>0)]):
                    if j==0: pred,frames=cmd[:,2],np.full(len(ids),end)
                    elif j==1: pred,frames=cmd[:,1],np.full(len(ids),45)
                    else: pred,frames=np.where(test,cmd[:,1],cmd[:,2]),np.where(test,45,end)
                    np.testing.assert_array_equal(pred,f['pred'][:,j])
                    np.testing.assert_array_equal(frames,f['frames'][:,j])
                if cond=='aligned':np.testing.assert_array_equal(cmd[:,2],np.where(expected==11,-1,expected))
                else:
                    assert f['recipe'].shape==(len(ids),4)
                    assert np.isin(f['recipe'][:,[0,2]],ids).all()
                    assert np.all((f['leading']>=5)&(f['leading']<=45))
            files.append(p)
        files.append(DIR/f'cost{h}.json')
    cpu=sum(read(DIR/f'cost{h}.json')['wall_cpu'][1] for h in range(1,7))
    assert cpu+read(DIR/'pilot.json')['wall_cpu'][1]<=1800 and read(DIR/'campaign.json')['wall_seconds']<=1800
    write(DIR/'audit.json',dict(cpu_seconds=cpu,members={p.name:sha(p) for p in files},
               code={n:sha(HERE/n) for n in ['PROTOCOL.md','prefix_worker.py','evaluate.py','pilot.py']}))
    with tarfile.open(ARCHIVE,'x:gz') as tar:
        for p in files+[DIR/'audit.json']: tar.add(p,arcname=p.name)


def rate(event,group):
    return float(event[group].mean()) if group.any() else None


def cell(f,y,cond):
    known=np.isin(y,f['base'])&(y!=11)
    unknown=~np.isin(y,f['base'])&(y!=11)
    idle=y==11
    end=90 if cond=='aligned' else 135
    out={}
    for j,key in enumerate(ARMS):
        frame=f['frames'][:,j];p=f['pred'][:,j]
        released=p>=0
        early=released&(frame==45)
        premature=released & ~idle & (frame<=f['leading'])
        correct=known&(p==y)&~premature
        wrong=released&~correct
        # Cost of an ideal short-circuit implementation, using measured batched component means.
        ticks=f['times'][:,1]/len(y)
        first=f['base'][f['logits'][:,0].argmax(1)]
        eligible30=(f['margin'][:,0]>=0)&(first!=11)
        agree45=(f['frames'][:,3]==45)
        visits={'deadline':[0,0,1,0],'fixed45':[0,1,0,0],
                'single':[0,1,(frame==end).mean(),0],
                'agree':[1,eligible30.mean(),(frame==end).mean(),0],
                'posture':[1,eligible30.mean(),(frame==end).mean(),agree45.mean()]}[key]
        out[key]=dict(frames=float(frame.mean()),early=early.mean(),fallback=float((frame==end).mean()) if j>=2 else None,
            correct_known=rate(correct,known),wrong_known=rate(wrong,known),unknown_false=rate(released,unknown),
            idle_false=rate(released,idle),early_correct=int((early&correct).sum()),early_wrong=int((early&wrong).sum()),
            premature=int(premature.sum()),known=int(known.sum()),unknown=int(unknown.sum()),idle=int(idle.sum()),
            frames_from_onset_if_correct=float((frame-f['leading'])[correct].mean()) if correct.any() else None,
            modeled_cpu_ms_per_clip=float(1000*np.dot(ticks,visits)),expected_host_passes=sum(visits),
            expected_detector_passes=sum(visits[:3]))
    return out


def score():
    receipt=read(DIR/'PRIVATE_READBACK.json')
    assert receipt['raw_readback_verified'] and receipt['owner_only'] and receipt['sha256']==sha(ARCHIVE)
    members={**read(DIR/'audit.json')['members'],'audit.json':sha(DIR/'audit.json')}
    with tarfile.open(ARCHIVE) as tar:
        assert set(tar.getnames())==set(members)
        for n,d in members.items(): assert sha(DIR/n)==d==hashlib.file_digest(tar.extractfile(n),'sha256').hexdigest()
    assert sha(IDS)==read(previous.PROJECT/'results/cloud_20261128_registration_transport/PILOT.json')['inputs']['ids']
    (DIR/'score_once.lock').touch(exist_ok=False)
    with np.load(IDS) as f:
        labels=dict(zip(f['ids'],f['labels']))
        people=dict(zip(f['ids'],f['users']))
    summary={}
    for cond in ['aligned','stream']:
        rows=[]
        for h in range(1,7):
            if cond=='stream' and h==2: continue
            with np.load(DIR/f'{cond}{h}.npz') as f:
                ids=f['ids']
                assert all(people[i]==h for i in ids)
                y=np.asarray([labels[i] for i in ids])
                if cond=='stream':assert all(labels[i]==11 and people[i]==h for i in f['recipe'][:,[0,2]].ravel())
                rows.append(dict(held=h,n=len(y),support=np.bincount(y,minlength=12).tolist(),arms=cell(f,y,cond)))
        means={}
        for a in ARMS:
            means[a]={}
            for k in rows[0]['arms'][a]:
                vals=[r['arms'][a][k] for r in rows if r['arms'][a][k] is not None]
                if k in ['early_correct','early_wrong','premature','known','unknown','idle']:v=int(sum(vals))
                else:v=float(np.mean(vals)) if vals else None
                means[a][k]=v
        ref,candidate=means['deadline'],means['posture']
        checks=dict(frames=ref['frames']-candidate['frames']>=5,
                    known=candidate['correct_known']>=ref['correct_known']-.01,
                    unknown=candidate['unknown_false']<=ref['unknown_false']+.01,
                    idle=candidate['idle_false']<=ref['idle_false']+.01)
        if cond=='stream':
            checks['fewer_early_errors']=candidate['early_wrong']<means['agree']['early_wrong']
            checks['retain_early_correct']=candidate['early_correct']>=.5*means['agree']['early_correct']
        summary[cond]=dict(rows=rows,means=means,checks=checks)
    write(DIR/'SUMMARY.json',dict(conditions=summary,passed=all(all(x['checks'].values()) for x in summary.values())))


if __name__=='__main__':{'seal':seal,'score':score}[sys.argv[1]]()
