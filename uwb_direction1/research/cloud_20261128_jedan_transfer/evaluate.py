"""Audit and archive the fitted UWB detectors before one held-user release."""
import json
import math
import sys
import tarfile

import numpy as np
from experiment import ROOT, HERE, KNOWN, IDS, HOST, PIN, split, read, save, digest

ARMS=('native','echo_attached','echo_alone','joint_attached','joint_alone','ed_alone','re_alone')


def audit_pack():
    records={}
    for h in range(1,7):
        d=ROOT/f'held{h}'
        ids,tr,ca,te,_,_=split(h)
        assert len(set(np.r_[ids[tr],ids[ca],ids[te]]))==len(tr)+len(ca)+len(te)
        assert digest(d/'production.npz')==digest(d/'replay.npz')
        history=read(d/'history.json')
        assert 1+int(np.argmin(np.asarray(history['epochs'])[:,2]))==history['best']
        ref=HOST/'production'/f'held{h}.npz'
        assert digest(ref)==PIN['members'][f'production/held{h}.npz']
        with np.load(d/'production.npz') as p,np.load(ref) as r:
            for key,rows in [('train',tr),('validation',ca),('test',te)]:
                np.testing.assert_array_equal(p[key],ids[rows])
            np.testing.assert_array_equal(p['pred'],r['pred'])
            np.testing.assert_array_equal(p['scores'][:,:3],r['scores'])
            np.testing.assert_array_equal(p['cuts'][:3],r['thresholds'])
            distances=p['d'].astype('float64')
            w=np.exp(-(distances-distances.min(1,keepdims=True))/.7)
            ed=(w*distances).sum(1)/w.sum(1)
            side=-(.2*ed+.8*p['re'].astype('float64'))
            host=np.r_[r['cal_host'],r['scores'][:,0]]
            both=np.c_[host,side]
            a,b,c=np.percentile(both[:len(ca)],[25,50,75],axis=0)
            fused=((both-b)/np.maximum(c-a,1e-8)).sum(1)
            extra=np.c_[fused,side,-ed,-p['re']]
            np.testing.assert_allclose(p['scores'][:,3:],extra[len(ca):],rtol=5e-5,atol=2e-5)
            cutoff=np.sort(extra[:len(ca)],axis=0)[len(ca)-math.ceil(.95*len(ca))]
            np.testing.assert_allclose(p['cuts'][3:],cutoff,rtol=5e-5,atol=2e-5)
            assert np.isfinite(p['scores']).all() and np.isfinite(p['cuts']).all()
        records[d.name]={n:digest(d/n) for n in ('production.npz','replay.npz','best.pt','history.json','time.json')}
    save(ROOT/'audit.json',dict(records=records,input=read(ROOT/'input.json'),replay_files=6,
         reference='native and echo scores, class IDs and thresholds match original case-1 files exactly'))
    out=ROOT/'archive'
    out.mkdir(exist_ok=False)
    archive=out/'uwb_jedan_x4_case1_v1.tgz'
    paths=[ROOT/n for n in ('PILOT.json','audit.json','input.json')]
    paths.extend(path for path in sorted(ROOT.glob('held*/*')) if path.name!='replay.npz')
    paths.extend(HERE/n for n in ('PROTOCOL.md','experiment.py','evaluate.py'))
    members={}
    with tarfile.open(archive,'w:gz',compresslevel=3) as f:
        for path in paths:
            n=str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else 'source/'+path.name
            members[n]=digest(path)
            f.add(path,arcname=n)
    parts=[]
    with archive.open('rb') as f:
        while data:=f.read(8*1024*1024):
            p=out/(archive.name+f'.part{len(parts):03d}')
            p.write_bytes(data)
            parts.append(dict(name=p.name,bytes=len(data),sha256=digest(p)))
    save(out/'index.json',dict(name=archive.name,bytes=archive.stat().st_size,sha256=digest(archive),
                               members=members,chunks=parts,audit_sha256=digest(ROOT/'audit.json')))


def metrics(y,pred,score,cut):
    k=np.isin(y,KNOWN)
    u=np.sort(score[~k])
    rank=(np.searchsorted(u,score[k],'left')+np.searchsorted(u,score[k],'right'))/(2*len(u))
    correct=(pred[k]==y[k])
    released=score>=cut
    return dict(oscr=float((rank*correct).mean()),auroc=float(rank.mean()),
                unknown_far=float(released[~k].mean()),known_coverage=float(released[k].mean()),
                correct_known_accept=float((correct&released[k]).mean()),
                accepted_by_class=np.bincount(y[released],minlength=12).tolist())


def release():
    manifest=read(ROOT/'PRIVATE_READBACK.json')
    assert manifest['verified'] and manifest['raw_readback_verified'] and manifest['owner_only']
    assert manifest['audit_sha256']==digest(ROOT/'audit.json')
    for folder,record in read(ROOT/'audit.json')['records'].items():
        for n,fingerprint in record.items(): assert digest(ROOT/folder/n)==fingerprint
    (ROOT/'score_once.lock').touch(exist_ok=False)
    with np.load(IDS) as f:
        ids,people,labels=(f[k] for k in ('ids','users','labels'))
    rows=[]
    for h in range(1,7):
        d=ROOT/f'held{h}'
        y=labels[people==h]
        k=np.isin(y,KNOWN)
        with np.load(d/'production.npz') as p:
            np.testing.assert_array_equal(p['test'],ids[people==h])
            row=dict(held=h,known_top1=float((p['pred'][k]==y[k]).mean()),
                     class_support=np.bincount(y,minlength=12).tolist(),train_n=len(p['train']),
                     known_n=int(k.sum()),unknown_n=int((~k).sum()),arms={})
            for j,a in enumerate(ARMS):
                row['arms'][a]=metrics(y,p['pred'],p['scores'][:,j],p['cuts'][j])
        hist=read(d/'history.json')
        row.update(best_epoch=hist['best'],epochs_run=len(hist['epochs']),cost=read(d/'time.json'))
        rows.append(row)
    means={a:{k:float(np.mean([r['arms'][a][k] for r in rows]))
              for k in ('oscr','auroc','unknown_far','known_coverage','correct_known_accept')} for a in ARMS}
    paired={k:[100*(r['arms']['echo_attached'][k]-r['arms']['joint_attached'][k]) for r in rows]
            for k in means['native']}
    avg={k:float(np.mean(x)) for k,x in paired.items()}
    wins=sum(x>1e-9 for x in paired['oscr'])
    conditions=dict(mean_gain=avg['oscr']>=1-1e-9,user_wins=wins>=4,lower_far=avg['unknown_far']<-1e-9,
                    correct_known_cost=avg['correct_known_accept']>=-1-1e-9)
    save(ROOT/'SUMMARY.json',dict(rows=rows,mean=means,paired_echo_minus_joint_pp=paired,
         mean_paired_pp=avg,wins=wins,conditions=conditions,passed=all(conditions.values()),
         worst_oscr={a:min(r['arms'][a]['oscr'] for r in rows) for a in ARMS}))


if __name__=='__main__':
    if sys.argv[1]=='audit': audit_pack()
    elif sys.argv[1]=='release': release()
    else: raise ValueError('mode')
