from pathlib import Path
import hashlib
import json
import resource
import sys
import tarfile
import time
import numpy as np
from quota import calibrate,values,select

HERE=Path(__file__).resolve().parent
RESULTS=HERE.parents[1]/'results'
ROOT=Path('/workspace/uwb-prompt-quota')
ALT=Path('/workspace/uwb-command-alternative')
REVIEW=Path('/workspace/uwb-command-review')
IDS=Path('/workspace/uwb-motif-private/production/source_ids.npz')
OLD=HERE.parent/'cloud_20261128_command_alternative'
sys.path.insert(0,str(OLD))
from alternative import propose


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def clock():return np.array([time.monotonic(),time.process_time()])
def write(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')


def fold(case,h,meta,index,altpin,reviewpin,pilot):
    name=f'case{case}_held{h}.npz'
    assert sha(ALT/name)==altpin[name] and sha(REVIEW/name)==reviewpin[name]
    with np.load(ALT/name) as f,np.load(REVIEW/name) as q:
        all_ids,active,native=f['ids'],f['active'],f['native']
        source_ids,people=meta['ids'],meta['users']
        np.testing.assert_array_equal(all_ids,source_ids[people==h])
        np.testing.assert_array_equal(active,(native>=0)&(native!=11))
        assert set(f['train'])<=set(source_ids[~np.isin(people,[h,h%6+1])])
        cal=f['calibration']
        assert set(cal)<=set(source_ids[people==h%6+1])
        val_ids=cal[f['cal_active']]
        labels=meta['labels'][[index[i] for i in val_ids]]
        cd,classes=f['cal_dist'],f['classes']
        cal_proposal=propose(f['cal_issued'],cd,classes,float(f['threshold']))
        scale,table,cut=calibrate(cd,labels,cal_proposal,classes)
        if pilot:
            s=values(cd,cal_proposal,classes,scale)
            picks=select(s,np.arange(len(s)),table,cut)
            return dict(validation_issued=len(s),eligible=int((s>0).sum()),picks=picks.sum(1).tolist())
        ids=all_ids[active]
        np.testing.assert_array_equal(ids,q['ids'])
        np.testing.assert_array_equal(native[active],q['pred'])
        proposal=propose(q['pred'],q['dist'],classes,float(f['threshold']))
        np.testing.assert_array_equal(proposal,f['proposal'])
        s=values(q['dist'],proposal,classes,scale)
    hashes=np.array([hashlib.sha256(f'x4-quota-v1/{i}'.encode()).hexdigest() for i in ids])
    first=hashes.argsort()
    orders=np.stack([first,first[::-1],np.lexsort((hashes,native[active]))])
    picks=np.stack([select(s,order,table,cut) for order in orders])
    return dict(all_ids=all_ids,active=active,native=native,classes=classes,proposal=proposal,score=s,
                table=table,scale=scale,cut=cut,orders=orders,picks=picks,val_ids=val_ids,
                val_scores=values(cd,cal_proposal,classes,scale),cal_proposal=cal_proposal)


def run(mode):
    resource.setrlimit(resource.RLIMIT_CPU,(300,300))
    ROOT.mkdir(exist_ok=True,mode=0o700)
    t=clock()
    alt=read(RESULTS/'cloud_20261128_command_alternative/FREEZE.json')
    rev=read(RESULTS/'cloud_20261128_command_review/FREEZE.json')
    assert sha(IDS)==alt['inputs']['ids']==rev['inputs']['ids']
    assert sha(OLD/'alternative.py')==alt['adapter']
    files=[]
    with np.load(IDS) as meta:
        assert len(set(meta['ids']))==len(meta['ids'])==6900 and set(meta['users'])==set(range(1,7))
        index={v:i for i,v in enumerate(meta['ids'])}
        for case in range(2,6):
            for h in range(1,7):
                state=fold(case,h,meta,index,alt['files'],rev['files'],mode=='pilot')
                if mode=='pilot':
                    write(ROOT/'pilot.json',dict(**state,wall_cpu=(clock()-t).tolist()))
                    return
                p=ROOT/f'case{case}_held{h}.npz'
                if mode=='prepare':
                    with p.open('xb') as fp:np.savez_compressed(fp,**state)
                else:
                    assert mode=='replay'
                    with np.load(p) as f:
                        for k,v in state.items():np.testing.assert_array_equal(v,f[k])
                files.append(p)
    write(ROOT/(mode+'.json'),dict(cells=len(files),wall_cpu=(clock()-t).tolist()))
    if mode=='replay':
        files.extend(ROOT/n for n in ('pilot.json','prepare.json','replay.json'))
        write(ROOT/'FREEZE.json',dict(files={p.name:sha(p) for p in files},ids=sha(IDS),adapter=alt['adapter'],
              code={n:sha(HERE/n) for n in ('PROTOCOL.md','quota.py','campaign.py','release.py')}))
        with tarfile.open(ROOT/'prompt_quota_v1.tgz','x:gz') as tar:
            for p in files+[ROOT/'FREEZE.json']:tar.add(p,arcname=p.name)


if __name__=='__main__':run(sys.argv[1])
