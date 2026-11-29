from collections import Counter
import hashlib
from itertools import combinations
import json
from pathlib import Path
import resource
import sys
import tarfile
import time
import numpy as np
from scipy.optimize import linear_sum_assignment
from checklist import ARMS, assignment, scores

HERE=Path(__file__).resolve().parent
RESULTS=HERE.parents[1]/'results'
FAMILY=Path('/workspace/uwb-family-feedback')
ROOT=Path('/workspace/uwb-rehearsal')
IDS=Path('/workspace/uwb-motif-private/production/source_ids.npz')
sys.path.insert(0,str(HERE.parent/'cloud_20261129_family_feedback'))
from family_hint import posterior, temperature


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(name, value):
    (ROOT/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def clock():
    return np.array([time.monotonic(),time.process_time()])


def draw_sessions(y, base, case, h, phase, distractor, menu):
    pools={int(c):np.flatnonzero(y==c) for c in np.unique(y)}
    if any(len(pools.get(c,()))<2 for c in menu):
        return None
    backgrounds=[c for c,rows in pools.items() if len(rows)>=2 and c not in menu and
                 ((c in base) if distractor==0 else (c not in base and c!=11))]
    if not backgrounds:
        return None
    batches=[]
    truth=[]
    for typ in range(4):
        present=np.arange(3)!=typ-1
        for rep in range(8 if phase==0 else 24):
            rng=np.random.default_rng(np.random.SeedSequence([20261129,case,h,phase,distractor,*menu,typ,rep]))
            repeat=rng.choice(np.flatnonzero(present)) if typ else -1
            rows=[]
            for i,c in enumerate(menu):
                if present[i]:
                    rows.extend(rng.choice(pools[c],1+int(i==repeat),replace=False))
            back=rng.choice(backgrounds)
            rows.extend(rng.choice(pools[back],2,replace=False))
            batches.append(rng.permutation(rows))
            truth.append(present)
    batches=np.stack(batches)
    truth=np.stack(truth)
    assert np.all(np.diff(np.sort(batches,axis=1),axis=1)>0)
    np.testing.assert_array_equal((y[batches][:,:,None]==menu).any(axis=1),truth)
    return batches,truth


def parameters(z,d,scale,native):
    return posterior(z.astype(float)),posterior(-d.astype(float)/scale),native


def measure(pred,truth):
    hit=pred==truth[:,None,:]
    exact=hit.all(axis=2)
    missing=~truth
    false=(pred & missing[:,None,:]).sum(axis=(0,2))/missing.sum()
    repeat=((~pred) & truth[:,None,:]).sum(axis=(0,2))/truth.sum()
    return np.stack([false,repeat,(false+repeat)/2,exact.mean(0),
                     exact[truth.all(1)].mean(0),exact[missing.any(1)].mean(0)])



def calibrate(base,val,y,case,h):
    neg=[]
    menus=[]
    for menu in combinations(sorted(int(c) for c in base if c!=11),3):
        batch=draw_sessions(y,base,case,h,0,0,menu)
        if batch is None: continue
        rows,truth=batch
        s=scores(*(x[rows] for x in val),base,menu)
        neg.append(s.transpose(1,0,2)[:,~truth])
        menus.append(menu)
    if not neg: raise ValueError('No supported validation menus')
    omitted=np.concatenate(neg,axis=1)
    n=omitted.shape[1]
    cuts=np.sort(omitted,axis=1)[:,n-1-n//10]
    cuts[0]=0.5
    assert np.all((omitted[1:]>cuts[1:,None]).sum(1)<=n//10)
    return cuts,menus,n


def prepare(mode):
    tick=clock()
    pins=read(RESULTS/'cloud_20261129_family_feedback/FREEZE.json')
    assert sha(IDS)==pins['ids']
    files=[]
    cells=[]
    with np.load(IDS) as m:
        ids,users=m['ids'],m['users']
        assert len(set(ids))==len(ids)==6900 and set(users)==set(range(1,7))
        lookup={v:i for i,v in enumerate(ids)}
        for case in range(2,6):
            for h in range(1,7):
                key=f'case{case}_held{h}.npz'
                path=FAMILY/key
                assert sha(path)==pins['files'][key]
                with np.load(path) as f:
                    base=f['base']
                    cal=f['validation']
                    assert set(cal)<=set(ids[users==h%6+1]) and set(f['train'])<=set(ids[~np.isin(users,[h,h%6+1])])
                    np.testing.assert_array_equal(f['ids'],ids[users==h])
                    vy=m['labels'][[lookup[i] for i in cal]]
                    assert np.isin(vy,base).all()
                    scale=temperature(f['vd'])
                    assert scale==float(f['scale'])
                    vn=np.where(f['vs'],-1,base[f['vz'].argmax(1)])
                    val=parameters(f['vz'],f['vd'],scale,vn)
                    tt=clock()
                    cuts,menus,n=calibrate(base,val,vy,case,h)
                    calibration_time=(clock()-tt).tolist()
                    # Independent assignment audit on real validation scores.
                    for a in val[0][:30,:3].reshape(-1,5,3):
                        def best(mat):
                            i,j=linear_sum_assignment(-mat)
                            return mat[i,j].sum()
                        np.testing.assert_allclose(assignment(a[None])[0],
                            [best(a)-best(np.delete(a,i,axis=1)) for i in range(3)],atol=1e-12)
                    if mode=='pilot':
                        save('pilot.json',dict(case=case,h=h,validation_rows=len(cal),menus=len(menus),
                             absent_decisions=n,wall_cpu=(clock()-tick).tolist(),calibration_wall_cpu=calibration_time))
                        return
                    host,det,native=parameters(f['logits'],f['distances'],scale,f['native'])
                    values=dict(base=base,ids=f['ids'],cal=cal,host=host,det=det,native=native,cuts=cuts,
                                menus=np.array(menus),n=n)
                dest=ROOT/key
                if mode=='prepare':
                    with dest.open('xb') as fp: np.savez_compressed(fp,**values)
                else:
                    with np.load(dest) as f:
                        for k,v in values.items():np.testing.assert_array_equal(f[k],v)
                files.append(dest)
                cells.append(dict(case=case,h=h,calibration_n=n,validation_menus=len(menus),cuts=cuts.tolist()))
    save(mode+'.json',dict(wall_cpu=(clock()-tick).tolist(),cells=cells))
    if mode=='replay':
        files.extend(ROOT/n for n in ('pilot.json','prepare.json','replay.json'))
        save('FREEZE.json',dict(files={p.name:sha(p) for p in files},ids=sha(IDS),
             source_manifest=sha(RESULTS/'cloud_20261129_family_feedback/FREEZE.json'),
             code={n:sha(HERE/n) for n in ('PROTOCOL.md','checklist.py','experiment.py')}))
        with tarfile.open(ROOT/'rehearsal_v1.tgz','x:gz') as tar:
            for p in files+[ROOT/'FREEZE.json']:tar.add(p,arcname=p.name)


def release():
    tick=clock()
    freeze=read(ROOT/'FREEZE.json')
    assert read(ROOT/'PRIVATE_READBACK.json')['sha256']==sha(ROOT/'rehearsal_v1.tgz')
    for n,v in freeze['files'].items():assert sha(ROOT/n)==v
    for n,v in freeze['code'].items():assert sha(HERE/n)==v
    assert sha(IDS)==freeze['ids']
    (ROOT/'once.lock').touch(exist_ok=False)
    with np.load(IDS) as m:labels=dict(zip(m['ids'],m['labels']))
    metrics=np.empty((6,4,2,6,len(ARMS)))
    details=[]
    total=0
    with tarfile.open(ROOT/'sessions_v1.tgz','x:gz') as tar:
        for case in range(2,6):
            for h in range(1,7):
                key=f'case{case}_held{h}.npz'
                arrays={}
                with np.load(ROOT/key) as f:
                    ids,base,cut=f['ids'],f['base'],f['cuts']
                    vals=[f[k] for k in ('host','det','native')]
                y=np.array([labels[i] for i in ids])
                for d in range(2):
                    rows_out=[]
                    skipped=[]
                    sampled=Counter()
                    for menu in combinations(sorted(int(c) for c in base if c!=11),3):
                        session=draw_sessions(y,base,case,h,1,d,menu)
                        if session is None:
                            skipped.append(menu)
                            continue
                        rows,truth=session
                        s=scores(*(x[rows] for x in vals),base,menu)
                        pred=s>cut[None,:,None]
                        tag='_'.join(map(str,(d,*menu)))
                        for k,v in [('ids',ids[rows]),('scores',s),('calls',pred),('truth',truth)]:
                            arrays[tag+'_'+k]=v
                        sampled.update(y[rows].ravel().tolist())
                        rows_out.append(measure(pred,truth))
                        total+=len(rows)
                    assert rows_out
                    metrics[h-1,case-2,d]=np.mean(rows_out,axis=0)
                    details.append(dict(case=case,h=h,background=d,skipped=skipped,menus=len(rows_out),
                                        clip_uses={str(k):v for k,v in sampled.items()},menu_metrics=np.array(rows_out).tolist()))
                dst=ROOT/('decisions_'+key)
                with dst.open('xb') as fp:np.savez_compressed(fp,**arrays)
                tar.add(dst,arcname=dst.name)
    people=metrics.mean(axis=(1,2))
    overall=people.mean(0)
    advantage=people[:,2,:]-people[:,2,-1][:,None]
    # Keep the user axis explicit for the paired method contrast.
    gain=advantage.mean(0)
    wins=(advantage>0).sum(0)
    save('SUMMARY.json',dict(arms=ARMS,metrics=['false_complete','needless_repeat','balanced_error','exact','all_present_exact','omission_exact'],
         total=total,overall=overall.tolist(),per_person=people.tolist(),per_background=metrics.mean(axis=(0,1)).tolist(),
         worst_balanced_error=people[:,2].max(axis=0).tolist(),gain=gain.tolist(),wins=wins.tolist(),
         practical=bool(gain[0]>=.05 and wins[0]>=4 and overall[0,-1]<=.15 and overall[1,-1]<=.35),
         incremental=bool(gain[4]>=.02 and wins[4]>=4 and (gain[[2,3,5]]>0).all()),details=details,
         archive_sha=sha(ROOT/'sessions_v1.tgz'),wall_cpu=(clock()-tick).tolist()))


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True,mode=0o700)
    resource.setrlimit(resource.RLIMIT_CPU,(300,300))
    mode=sys.argv[1]
    if mode in ('pilot','prepare','replay'):prepare(mode)
    elif mode=='score':release()
    else:raise ValueError(mode)
