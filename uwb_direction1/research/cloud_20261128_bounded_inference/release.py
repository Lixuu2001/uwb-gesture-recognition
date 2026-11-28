"""One release of the raw timing campaign and independent archive reconstruction."""
import hashlib
import sys
import torch
import tarfile
import numpy as np
from benchmark import ARMS,ARCHIVE,HERE,ROOT,TRAINED,previous,read,sha,write
from prefix_worker import HOST,IDS


def archive_check(case,h):
    name=f'case{case}_held{h}'
    keys=read(previous.PROJECT/'results/cloud_20261128_registration_transport/AUDIT.json')['members']
    for key in ['routing.npz','detector.npz']:
        assert keys[name+'/'+key]==sha(TRAINED/name/key)
    previous.bound(HOST/name/'production.npz',name+'/production.npz','cloud_20261128_inspector_transport')
    with np.load(HOST/name/'production.npz') as p,np.load(TRAINED/name/'detector.npz') as d,np.load(TRAINED/name/'routing.npz') as r:
        n=len(p['test'])
        np.testing.assert_array_equal(p['test'],r['test'])
        np.testing.assert_array_equal(p['known'],r['classes'])
        native=p['scores'][:,0]
        # Registration archives store all class distances, not their weighted mean.
        distances=torch.from_numpy(d['d'][-n:])
        ed=(torch.softmax(-distances/.7,dim=1)*distances).sum(1).numpy()
        re=d['re'][-n:]
        side=-(.2*ed+.8*re)
        assert np.isfinite(native).all() and np.isfinite(side).all() and (native<=0).all()
        assert (ed>=0).all() and (re>=0).all() and (d['scale']>0).all()
        def margin(host,detector):
            return ((host-d['center'][0])/d['scale'][0]+
                    (detector-d['center'][1])/d['scale'][1]-float(d['cut']))
        full=margin(native,side.astype('d'))
        upper=margin(0.,side.astype('d'))
        reverse=margin(native,0.)
        skipped=upper < -1e-8
        stored=d['scores'][-n:]-float(d['cut'])
        exact=r['decisions'][0,:,0]
        derived=np.where(full>=0,p['pred'],-1)
        result=dict(case=case,person=h,n=n,classes=p['known'].tolist(),skipped=int(skipped.sum()),
            reverse_skippable=int((reverse < -1e-8).sum()),
            max_archive_margin_difference=float(abs(full-stored).max()),
            full_decision_mismatches=int(np.sum(exact!=derived)),
            bound_missed_accepts=int(np.sum(skipped&(exact>=0))),
            upper_violations=int(np.sum(upper+1e-12<full)))
        if case==2:
            with np.load(ROOT/f'fold{h}.npz') as live:
                np.testing.assert_array_equal(live['ids'],p['test'])
                result.update(live_max_bound_difference=float(abs(upper-live['bound1_aux']).max()),
                    live_skip_disagreements=int(np.sum(skipped!=(live['bound1_aux'] < -1e-8))))
        return result


def main():
    freeze=read(ROOT/'freeze.json')
    receipt=read(ROOT/'PRIVATE_READBACK.json')
    assert receipt['owner_only'] and receipt['raw_readback_verified'] and sha(ARCHIVE)==receipt['sha256']
    for key,f in [('source','screen.py'),('worker','benchmark.py'),('protocol','PROTOCOL.md')]:
        assert freeze[key]==sha(HERE/f)
    with tarfile.open(ARCHIVE) as tar:
        for name,expected in {**freeze['files'],'freeze.json':sha(ROOT/'freeze.json')}.items():
            assert sha(ROOT/name)==expected==hashlib.sha256(tar.extractfile(name).read()).hexdigest()
    (ROOT/'release_once.lock').touch(exist_ok=False)
    assert sha(IDS)==freeze['inputs']['ids']
    rows=[]
    for h in range(1,7):
        with np.load(ROOT/f'fold{h}.npz') as f:
            expected=f['archived']
            n=len(expected)
            times=freeze['times'][str(h)]
            cpu={a:float(np.median([t['wall_cpu'][1] for t in times if t['arm']==a])) for a in ARMS}
            wall={a:float(np.median([t['wall_cpu'][0] for t in times if t['arm']==a])) for a in ARMS}
            mismatches={a:[int(np.sum(f[f'{a}{rep}_cmd']!=expected)) for rep in (1,2)] for a in ARMS}
            skipped=(f['bound1_aux'] < -1e-8)
            replay_equal=all(np.array_equal(f[a+'1_aux'],f[a+'2_aux']) for a in ARMS)
            valid=all(np.isfinite(f[f'{a}{j}_aux']).all() for a in ARMS for j in (1,2))
            gap=f['bound1_aux']-f['full1_aux']
            with np.load(IDS) as manifest:
                held=manifest['users']==h
                np.testing.assert_array_equal(manifest['ids'][held],f['ids'])
                y=manifest['labels'][held]
            known=np.isin(y,[1,4,5,7,10])
            strata={key:dict(n=int(mask.sum()),skipped=int((skipped & mask).sum()))
                    for key,mask in [('known_active',known),('unknown',(y!=11)&~known),('idle',y==11)]}
            rows.append(dict(person=h,n=n,strata=strata,skipped=int(skipped.sum()),skip_rate=float(skipped.mean()),
                idle_shortcuts=int(f['idle1_aux'].sum()),cpu_seconds=cpu,wall_seconds=wall,
                cpu_ms={k:v*1000/n for k,v in cpu.items()},wall_ms={k:v*1000/n for k,v in wall.items()},
                saving_vs_faster=1-cpu['bound']/min(cpu['full'],cpu['idle']),saving_vs_full=1-cpu['bound']/cpu['full'],
                wall_saving_vs_faster=1-wall['bound']/min(wall['full'],wall['idle']),
                command_mismatches=mismatches,finite=valid,replay_equal=replay_equal,
                min_upper_minus_full=float(gap.min()),upper_violations=int(np.sum(gap< -1e-12))))
    saving=float(np.mean([r['saving_vs_faster'] for r in rows]))
    wins=sum(r['saving_vs_faster']>0 for r in rows)
    skip=float(np.mean([r['skip_rate'] for r in rows]))
    checks=dict(commands=all(not any(sum(d) for d in r['command_mismatches'].values()) for r in rows),
                bounds=all(r['finite'] and not r['upper_violations'] for r in rows),
                replay=all(r['replay_equal'] for r in rows),cost=saving>=.05,wins=wins>=4,skip=skip>=.1)
    write(ROOT/'SUMMARY.json',dict(rows=rows,mean_saving=saving,wins=wins,mean_skip=skip,checks=checks,passed=all(checks.values())))
    replicate()


def replicate():
    assert (ROOT/'release_once.lock').exists() and (ROOT/'SUMMARY.json').is_file()
    assert not (ROOT/'REPLICATION.json').exists()
    torch.set_num_threads(1)
    audit=[archive_check(c,h) for c in range(2,6) for h in range(1,7)]
    write(ROOT/'REPLICATION.json',dict(rows=audit,all_ok=all(r['max_archive_margin_difference']<1e-7 and
        not (r['full_decision_mismatches'] or r['upper_violations'] or r['bound_missed_accepts']) for r in audit)))


if __name__=='__main__':
    (replicate if sys.argv[1:]==['replicate'] else main)()
