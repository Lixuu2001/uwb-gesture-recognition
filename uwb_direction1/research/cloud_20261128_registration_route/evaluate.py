"""Seal the six paired folds, then release one report after private readback."""
import io
import sys
import tarfile
import numpy as np
from route import ROOT, HERE, ARMS, BASE, NEW, IDS, read, write, sha, select, route

ARCHIVE = ROOT / 'uwb_five_shot_registration_route_v1.tgz'


def seal():
    files = [ROOT/'pilot.json']
    all_test = []
    cpu = read(files[0])['batch_128'][1]
    for h in range(1,7):
        path = ROOT/f'held{h}.npz'
        tr,_,ca,_,te,support = select(h)
        with np.load(path) as f:
            for key,val in [('test',te),('support',support),('train',tr),('validation',ca)]:
                np.testing.assert_array_equal(f[key],val)
            assert len(set(np.r_[te,support.ravel(),tr,ca])) == len(te)+support.size+len(tr)+len(ca)
            for i,reg in enumerate(NEW):
                d = f['dist'][:, np.r_[0:6,6+3*i:9+3*i]]
                out = route(f['base'],reg,d,f['q'])
                np.testing.assert_array_equal(out,f['decisions'][i])
                keep = f['base'] >= 0
                np.testing.assert_array_equal(out[keep,2],f['base'][keep])
        all_test.extend(te.tolist())
        tm = ROOT/f'time{h}.json'
        cpu += read(tm)['wall_cpu'][1]
        files.extend([path,tm])
    assert len(all_test)==len(set(all_test))==6900 and cpu<1200
    members = {p.name:sha(p) for p in files}
    write(ROOT/'audit.json',dict(members=members,unique_queries=len(all_test),cpu_seconds=cpu,
                                 code={p.name:sha(p) for p in [HERE/'PROTOCOL.md',HERE/'route.py',HERE/'evaluate.py']}))
    with tarfile.open(ARCHIVE,'x:gz') as tar:
        for p in files+[ROOT/'audit.json']:
            tar.add(p,arcname=p.name)


def score():
    receipt = read(ROOT/'PRIVATE_READBACK.json')
    assert receipt['sha256']==sha(ARCHIVE) and receipt['raw_readback_verified'] and receipt['owner_only']
    audit = read(ROOT/'audit.json')
    import hashlib
    with tarfile.open(ARCHIVE,'r:gz') as tar:
        for name, expected in {**audit['members'],'audit.json':sha(ROOT/'audit.json')}.items():
            assert expected==sha(ROOT/name)==hashlib.sha256(tar.extractfile(name).read()).hexdigest()
    with np.load(IDS) as f:
        labels=dict(zip(f['ids'],f['labels']))
    (ROOT/'score_once.lock').touch(exist_ok=False)
    rows=[]
    for h in range(1,7):
        with np.load(ROOT/f'held{h}.npz') as f:
            y=np.array([labels[j] for j in f['test']])
            for i,reg in enumerate(NEW):
                groups=[np.isin(y,BASE),np.isin(y,reg),np.isin(y,NEW[1-i])]
                b,n,u=groups
                assert np.all(np.sum(groups,axis=0)==1)
                row=dict(held=h,assignment='AB'[i],support_by_class=np.bincount(y,minlength=12).tolist(),arms={})
                for j,arm in enumerate(ARMS):
                    pred=f['decisions'][i,:,j]
                    hit=(pred==y)
                    bc,nc,ur=hit[b].mean(),hit[n].mean(),(pred[u]<0).mean()
                    row['arms'][arm]=dict(base_correct=bc,new_correct=nc,residual_far=1-ur,
                                          utility=(bc+nc+ur)/3,base_as_new=np.isin(pred[b],reg).mean())
                reached=n & (f['base']<0)
                recovered=(f['decisions'][i,:,2]==y)&reached
                row['new_routing']=dict(total=int(n.sum()),reached=int(reached.sum()),correct=int(recovered.sum()),
                                        ceiling=reached.sum()/n.sum(),conditional=recovered.sum()/max(1,reached.sum()))
                classes=np.r_[BASE,reg]
                sets=f['dist'][:,np.r_[0:6,6+3*i:9+3*i]]<=f['q']
                contains=((classes[None,:]==y[:,None])&sets).any(1)
                row['native_sets']={key:{'true_in_set':float(contains[g].mean()),'singleton':float((sets[g].sum(1)==1).mean()),
                                         'empty':float((~sets[g].any(1)).mean())} for key,g in zip(('base','new','residual'),groups)}
                rows.append(row)
    means={arm:{k:np.mean([r['arms'][arm][k] for r in rows]) for k in rows[0]['arms'][arm]} for arm in ARMS}
    delta=[np.mean([r['arms']['base_first']['utility']-r['arms']['joint']['utility'] for r in rows if r['held']==h]) for h in range(1,7)]
    a,j,old=means['base_first'],means['joint'],means['base_only']
    gate=bool(np.mean(delta)>=.01 and sum(x>0 for x in delta)>=4 and a['new_correct']>=.20
              and a['base_correct']>=old['base_correct'] and a['residual_far']<=j['residual_far']+.02)
    write(ROOT/'SUMMARY.json',dict(rows=rows,means=means,person_deltas=delta,gate=gate))


if __name__=='__main__':
    {'seal':seal,'score':score}[sys.argv[1]]()
