"""Reconstruct every frozen decision before one joint held-out scoring pass."""
import hashlib
import json
import tarfile
import numpy as np
from dispatch import ARMS
from freeze import ARCHIVE,HERE,IDS,PDIR,POLICY,QDIR,QUEUES,RESULTS,ROOT,clock,read,sha,write


def audit():
    start=clock()
    pin=read(ROOT/'FREEZE.json')
    receipt=read(ROOT/'PRIVATE_READBACK.json')
    assert receipt['raw_readback_verified'] and sha(ARCHIVE)==receipt['sha256']
    assert sha(IDS)==pin['ids']
    for n,d in pin['code'].items():assert sha(HERE/n)==d
    for n,d in pin['parent'].items():assert sha(RESULTS/n/'FREEZE.json')==d
    qpin=read(RESULTS/QDIR/'FREEZE.json')['files']
    ppin=read(RESULTS/PDIR/'FREEZE.json')['files']
    with tarfile.open(ARCHIVE) as tar, np.load(IDS) as manifest:
        assert set(tar.getnames())==set(pin['members'])|{'FREEZE.json'}
        assert json.load(tar.extractfile('FREEZE.json'))==pin
        for name,digest in pin['members'].items():
            assert sha(ROOT/name)==digest==hashlib.sha256(tar.extractfile(name).read()).hexdigest()
            assert sha(QUEUES/name)==qpin[name] and sha(POLICY/name)==ppin[name]
            with np.load(ROOT/name) as f,np.load(QUEUES/name) as q,np.load(POLICY/name) as v:
                cls=f['classes']; native=f['native']; val=v['calibration']
                ids,users=manifest['ids'],manifest['users']
                h=int(name.split('held')[1].split('.')[0]); vp=users==h%6+1
                assert set(f['ids'])==set(ids[users==h]) and set(val)<=set(ids[vp])
                val_labels=dict(zip(ids[vp],manifest['labels'][vp]))
                vy=np.array([val_labels[i] for i in val]); active=v['cal_active']
                radii=[]
                for i,k in enumerate(cls):
                    ref=sorted(v['cal_dist'][vy[active]==k,i])
                    radii.append(ref[int(np.ceil(.9*(len(ref)-1)))] if ref else -np.inf)
                np.testing.assert_equal(radii,f['radius'])
                input_rows=np.flatnonzero((native>=0)&(native!=11))
                np.testing.assert_equal(f['ids'][input_rows],q['ids'])
                dist=q['dist']; logits=q['logits']; out=f['output']; cuts=f['cuts']
                for ix,menu in enumerate(f['menus']):
                    allowed=[i for i,k in enumerate(cls) if k in menu]
                    forbidden=[i for i,k in enumerate(cls) if k not in menu]
                    expected=np.repeat(np.where(np.isin(native,menu),native,-1)[None,:],5,axis=0)
                    for j,k in enumerate(input_rows):
                        if native[k] in menu:continue
                        t=min(allowed,key=lambda i:dist[j,i]); u=max(allowed,key=lambda i:logits[j,i])
                        sep=min(dist[j,forbidden])-dist[j,t]
                        expected[1:,k]=[cls[u],cls[t],cls[t] if sep>cuts[0] else -1,
                            cls[t] if sep>cuts[1] and dist[j,t]<=radii[t] else -1]
                    np.testing.assert_array_equal(expected,out[ix])
    return (clock()-start).tolist()


def outcomes(f,y):
    menus=f['menus']; actions=f['output']; active=f['classes'][f['classes']!=11]
    enabled=np.stack([np.isin(y,m) for m in menus])
    known=np.isin(y,active)
    shape=enabled.shape
    masks=dict(enabled=enabled,disabled=~enabled&known,unknown=np.broadcast_to(~known&(y!=11),shape),
               idle=np.broadcast_to(y==11,shape))
    supports={k:int(v.sum()) for k,v in masks.items()}
    stats={}
    for j,arm in enumerate(ARMS):
        out=actions[:,j]
        hit=out==y
        per=[float(hit[enabled&(y==t)].mean()) for t in active if np.any(enabled&(y==t))]
        counts=dict(enabled=int(hit[enabled].sum()),enabled_wrong=int(((out>=0)&~hit&enabled).sum()),
                    accuracy=int(np.sum(out==np.where(enabled,y,-1))))
        rates=dict(enabled=counts['enabled']/supports['enabled'],macro=float(np.mean(per)),
                   enabled_wrong=counts['enabled_wrong']/supports['enabled'],accuracy=counts['accuracy']/out.size)
        for k in ('disabled','unknown','idle'):
            counts[k]=int(np.sum((out>=0)&masks[k]))
            rates[k]=counts[k]/supports[k] if supports[k] else None
        stats[arm]=dict(counts=counts,rates=rates)
    return dict(clips=len(y),menus=len(menus),support=np.bincount(y,minlength=12).tolist(),active=active.tolist(),
                opportunities=supports,stats=stats)


def average(values):
    observed=[v for v in values if v is not None]
    return float(np.mean(observed)) if observed else None


def group(rows,cases):
    persons=[]
    for h in range(1,7):
        cells=[rows[f'case{c}_held{h}']['stats'] for c in cases]
        persons.append({arm:{k:average([r[arm]['rates'][k] for r in cells]) for k in cells[0][arm]['rates']} for arm in ARMS})
    means={a:{k:average([r[a][k] for r in persons]) for k in persons[0][a]} for a in ARMS}
    diffs={}
    for baseline in ('suppress','gap'):
        diffs[baseline]={}
        for k in means[baseline]:
            delta=[r['radius'][k]-r[baseline][k] for r in persons if r[baseline][k] is not None]
            diffs[baseline][k]=dict(n=len(delta),mean=average(delta),min=min(delta) if delta else None,
                                    max=max(delta) if delta else None,wins=sum(v>0 for v in delta))
    x=diffs['suppress']; add=diffs['gap']['accuracy']
    passed=(x['enabled']['mean']>=.02 and x['enabled']['wins']>=4 and x['disabled']['mean']<=.02
            and x['disabled']['max']<=.05 and x['unknown']['mean']<=.02
            and (x['idle']['mean'] is None or x['idle']['mean']<=.01))
    return dict(persons=persons,means=means,diffs=diffs,practical=passed,
                radius_increment=bool(add['mean']>=.005 and add['wins']>=4))


if __name__=='__main__':
    audit_time=audit()
    (ROOT/'score_once.lock').touch(exist_ok=False)
    start=clock()
    with np.load(IDS) as m:
        truth=dict(zip(m['ids'],m['labels']))
    rows={}
    for c in range(2,6):
        for h in range(1,7):
            name=f'case{c}_held{h}'
            with np.load(ROOT/(name+'.npz')) as f:
                rows[name]=outcomes(f,np.asarray([truth[k] for k in f['ids']]))
    primary=group(rows,[2]);transfer=group(rows,[3,4,5])
    practical=primary['practical'] and transfer['practical']
    write(ROOT/'SUMMARY.json',dict(rows=rows,primary=primary,transfer=transfer,practical=practical,
          radius_gate=practical and primary['radius_increment'] and transfer['radius_increment'],
          audit_wall_cpu=audit_time,score_wall_cpu=(clock()-start).tolist()))
