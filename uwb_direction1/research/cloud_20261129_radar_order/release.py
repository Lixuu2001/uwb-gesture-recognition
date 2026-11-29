"""Audit the privately read-back forecast file before a single held-label join."""
import io
import json
import tarfile

import numpy as np

from campaign import ARCHIVE, HERE, IDS, ORDERS, RAW, ROOT, clock, ranked, read, sha, write

ARMS = ('forward', 'energy', 'profile', 'oracle')


def audit():
    tick = clock()
    receipt = read(ROOT/'PRIVATE_READBACK.json')
    assert receipt['sha256'] == sha(ARCHIVE) and receipt['raw_readback_verified']
    fz = read(ROOT/'FREEZE.json')
    for name, digest in fz['code'].items():
        assert sha(HERE/name) == digest
    raw = np.load(RAW, mmap_mode='r')
    def independent(ids):
        x = np.asarray(raw[ids],dtype=float)
        # Average energy across time first, then across the 27 range bins of each band.
        e = (x*x).mean(axis=2).reshape(len(ids),3,7,27).mean(axis=-1)
        total = np.maximum(e.sum(axis=-1,keepdims=True),1e-30)
        return np.sqrt(e/total).mean(axis=0), np.log(total).mean(axis=0)
    assert sha(IDS) == fz['inputs']['ids']
    with np.load(IDS) as ids, tarfile.open(ARCHIVE) as tar:
        assert set(tar.getnames()) == set(fz['members']) | {'FREEZE.json'}
        assert json.load(tar.extractfile('FREEZE.json')) == fz
        by_person = {p:ranked(ids['ids'][ids['users']==p],p) for p in range(1,7)}
        for h in range(1,7):
            name = f'held{h}.npz'
            blob = tar.extractfile(name).read()
            import hashlib
            assert hashlib.sha256(blob).hexdigest() == fz['members'][name] == sha(ROOT/name)
            with np.load(io.BytesIO(blob)) as cell:
                src = sorted(set(by_person)-{h,h%6+1})
                np.testing.assert_array_equal(cell['source_ids'],[by_person[k][:64] for k in src])
                np.testing.assert_array_equal(cell['startup'].ravel(),by_person[h][:64])
                np.testing.assert_array_equal(cell['query'],by_person[h][64:320])
                refs = [np.mean(v,axis=0) for v in zip(*(independent(x) for x in cell['source_ids']))]
                for ref,key in zip(refs,('profile','energy')):
                    np.testing.assert_allclose(ref,cell[key],rtol=1e-11,atol=1e-12)
                for b, batch in enumerate(cell['startup']):
                    obs = independent(batch)
                    for j,wiring in enumerate(ORDERS):
                        for a,(r,v) in enumerate(zip(refs,obs)):
                            ports = min(ORDERS,key=lambda s: sum(np.linalg.norm(r[k]-v[wiring[s[k]]])**2 for k in range(3)))
                            np.testing.assert_array_equal(ports,cell['assigned'][b,j,a])
                            assert ORDERS[cell['effective'][b,j,a]] == tuple(wiring[k] for k in ports)
    return (clock()-tick).tolist()


def evaluate(cell,y):
    active = cell['active']
    known = np.isin(y,active)
    idle = y == 11
    unknown = ~(known|idle)
    assert known.any() and unknown.any()
    d = cell['commands']
    effective = cell['effective']
    keys = dict(forward=np.broadcast_to(np.arange(6),(4,6)),energy=effective[:,:,1],
                profile=effective[:,:,0],oracle=np.zeros((4,6),int))
    stats = {}
    for scenario,sl in [('miswired',slice(1,None)),('clean',slice(0,1))]:
        stats[scenario] = {}
        for arm,indices in keys.items():
            order = indices[:,sl]
            out = d[order]
            hit = out == y
            stats[scenario][arm] = dict(known=float(hit[:,:,known].mean()),
                macro=float(np.mean([hit[:,:,y==c].mean() for c in active if (y==c).any()])),
                wrong_known=float(((out[:,:,known]>=0)&~hit[:,:,known]).mean()),
                unknown=float((out[:,:,unknown]>=0).mean()), idle=float((out[:,:,idle]>=0).mean()) if idle.any() else None,
                agreement=float((out==d[0]).mean()), order=float((order==0).mean()))
    return dict(support=np.bincount(y,minlength=12).tolist(),active=active.tolist(),stats=stats,
                seconds=cell['seconds'].tolist())


def summarize(rows):
    avg = {}
    for s in ('miswired','clean'):
        avg[s]={a:{k:float(np.mean([r['stats'][s][a][k] for r in rows if r['stats'][s][a][k] is not None]))
                        for k in rows[0]['stats'][s][a]} for a in ARMS}
    def delta(s,a,k):
        return np.array([r['stats'][s]['profile'][k]-r['stats'][s][a][k] for r in rows])
    clean=delta('clean','forward','known')
    gain=delta('miswired','forward','known')
    inc=delta('miswired','energy','known')
    gate=dict(gain=float(gain.mean()),wins=int((gain>0).sum()),
              unknown=float(delta('miswired','forward','unknown').mean()),clean=float(clean.mean()),
              worst_clean=float(clean.min()),clean_unknown=float(delta('clean','forward','unknown').mean()),
              incremental=float(inc.mean()),incremental_wins=int((inc>0).sum()),
              incremental_unknown=float(delta('miswired','energy','unknown').mean()))
    practical=bool(gain.mean()>=.05 and gate['wins']>=4 and gate['unknown']<=.02 and clean.mean()>=-.01
                   and clean.min()>=-.05 and gate['clean_unknown']<=.01)
    added=bool(practical and inc.mean()>=.02 and gate['incremental_wins']>=4 and gate['incremental_unknown']<=.02)
    return dict(user_means=avg,paired=gate,practical_pass=practical,incremental_pass=added,persons=rows)


if __name__ == '__main__':
    elapsed=audit()
    import sys
    lock = ROOT/'once.lock'
    if sys.argv[1:] == ['--resume-missing-idle']:
        assert lock.is_file() and not (ROOT/'SUMMARY.json').exists()
        (ROOT/'resume_missing_idle.lock').touch(exist_ok=False)
    else:
        assert not sys.argv[1:]
        lock.touch(exist_ok=False)
    with np.load(IDS) as ids:
        truth=dict(zip(ids['ids'],ids['labels']))
    rows=[]
    for h in range(1,7):
        with np.load(ROOT/f'held{h}.npz') as cell:
            rows.append(evaluate(cell,np.array([truth[i] for i in cell['query']])))
    result=summarize(rows)
    result['audit_wall_cpu']=elapsed
    write(ROOT/'SUMMARY.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('persons','user_means')}))
