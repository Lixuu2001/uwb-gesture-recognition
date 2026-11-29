"""Release paired clean and disturbed accuracy after six-fold replay and archive readback."""
import hashlib
import json
import sys
import tarfile

from recognize import ARMS, OUT, HERE, gap, np, sha


def read(n):
    return json.loads((OUT/n).read_text())


def freeze():
    assert not (OUT/'freeze.json').exists()
    for phase in ('production','replay'):
        t=read(phase+'.json')
        assert set(t)==set(map(str,range(1,7))) and sum(r['wall_cpu'][1] for r in t.values())<900
    files=['pilot.json','pilot.npz','production.json','replay.json']+[f'held{i}.npz' for i in range(1,7)]
    for i in range(1,7):
        with np.load(OUT/f'held{i}.npz') as f:
            z=f['scores'];flags=f['flags']
            assert z.shape==(len(f['ids']),2,5,12)
            np.testing.assert_equal(z[:,0,0],z[:,1,-1])
            for condition in (0,1):
                for arm,det in ((1,0),(2,1),(3,0)):
                    mask=flags[:,condition,det]<0
                    np.testing.assert_equal(z[mask,condition,arm],z[mask,condition,0])
    gap.dump(OUT/'freeze.json',dict(files={n:sha(OUT/n) for n in files},labels=sha(gap.IDS),
             code={n:sha(HERE/n) for n in ('RECOGNITION.md','SCREEN.md','screen.py','recognize.py','score_copy.py')}))
    with tarfile.open(OUT/'copy_recognition_v1.tgz','x:gz') as tar:
        for n in files+['freeze.json']:
            tar.add(OUT/n,arcname=n)


def release():
    fz=read('freeze.json')
    receipt=read('PRIVATE_READBACK.json')
    archive=OUT/receipt['name']
    assert receipt['owner_only'] and receipt['raw_readback_verified'] and sha(archive)==receipt['sha256']
    assert sha(gap.IDS)==fz['labels']
    for n,v in fz['code'].items(): assert sha(HERE/n)==v
    with tarfile.open(archive) as tar:
        files=dict(fz['files'],**{'freeze.json':sha(OUT/'freeze.json')})
        assert set(tar.getnames())==set(files)
        for n,v in files.items():
            assert hashlib.sha256(tar.extractfile(n).read()).hexdigest()==v==sha(OUT/n)
    (OUT/'score_once.lock').touch(exist_ok=False)
    rows=[]
    with np.load(gap.IDS) as meta:
        for h in range(1,7):
            mask=meta['users']==h
            y=meta['labels'][mask]
            with np.load(OUT/f'held{h}.npz') as f:
                np.testing.assert_equal(meta['ids'][mask], f['ids'])
                ok=f['scores'].argmax(-1)==y[:,None,None]
                acc=ok.mean(0)
                macro=np.mean([ok[y==k].mean(0) for k in np.unique(y)],axis=0)
                flags=f['flags']
                rows.append(dict(h=h, support=np.bincount(y,minlength=12).tolist(),acc=acc.tolist(),
                          macro=macro.tolist(), clean_alarm=(flags[:,0]>=0).mean(0).tolist(),
                          exact=(flags[:,1]==f['injected'][:,None]).mean(0).tolist(),
                          fixed=(ok[:,1,1]&~ok[:,1,0]).sum().item(),broken=(ok[:,1,0]&~ok[:,1,1]).sum().item()))
    matrix=np.array([r['acc'] for r in rows])
    diffs=100*(matrix[:,:,1,None]-matrix)
    avg=diffs.mean(0)
    wins=(diffs>1e-10).sum(0)
    practical=avg[1,0]>=.5-1e-10 and wins[1,0]>=4 and avg[0,0]>=-.25-1e-10
    mechanism=all(avg[1,k]>=.25-1e-10 and wins[1,k]>=4 for k in (2,3))
    gap.dump(OUT/'SUMMARY.json',dict(arms=ARMS,conditions=['clean','modified'],rows=rows,
               mean=matrix.mean(0).tolist(),worst=matrix.min(0).tolist(),delta_cepstrum_pp=diffs.tolist(),
               practical=bool(practical),mechanism=bool(mechanism)))


if __name__=='__main__': {'freeze':freeze,'release':release}[sys.argv[1]]()
