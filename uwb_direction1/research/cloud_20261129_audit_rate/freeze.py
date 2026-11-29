import hashlib
import sys
import tarfile
from pathlib import Path
import numpy as np

from estimator import fit_tables, risk_cells
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'cloud_20261128_command_review'))
import review
from review import Host, previous, jedan, IDS, RAW, clock, read, sha, write

ROOT = Path('/workspace/uwb-audit-rate')
ARCHIVE = ROOT/'uwb_audit_rate_freeze_v1.tgz'
OLD = previous.PROJECT/'results/cloud_20261128_command_review'/'FREEZE.json'


def source_outputs(host, raw, ids):
    parts = []
    for chunk in np.array_split(ids, 8):
        x = raw[chunk]
        z, margin = host.checkpoint(x)
        idx = np.arange(len(x))
        dist, _, _ = jedan.extract(host.det, jedan.maps(x,idx).numpy(), idx)
        q = review.queues(2,0,chunk,host.base,z,margin,dist)
        parts.append((q['ids'],q['pred'],q['score'][0],q['score'][2]))
    return [np.concatenate(group) for group in zip(*parts)]


def prepare(h, raw, ids, users, source_truth, pins):
    start = clock()
    host = Host(h)
    source = sorted(set(range(1,7)) - {h, h%6+1})
    selected, accepted, preds, cells, errors, scores, who = [], [], [], [], [], [], []
    for person in source:
        def key(i):
            return hashlib.sha256(f'audit-rate-v1/{person}/{i}'.encode()).digest()
        clips = np.array(sorted(ids[users==person],key=key)[:256])
        kept, pred, margin, diff = source_outputs(host,raw,clips)
        selected.append(clips)
        accepted.extend(kept)
        preds.extend(pred)
        scores.extend(zip(margin,diff))
        who.extend([person]*len(pred))
        cells.extend(risk_cells(margin,diff))
        errors.extend([source_truth[i]!=k for i,k in zip(kept,pred)])
    full, simple = fit_tables(cells,errors)
    np.savez_compressed(ROOT/f'source{h}.npz', source=source,selected=selected,ids=accepted,
                        pred=preds,cells=cells,error=errors,score=scores,people=who,full=full,margin=simple)
    for case in range(2,6):
        name=f'case{case}_held{h}.npz'
        archive=review.ROOT/name
        assert sha(archive)==pins['files'][name]
        with np.load(archive) as q:
            test=q['ids']
            assert set(test)<=set(ids[users==h])
            cell=risk_cells(q['score'][0],q['score'][2])
            n=len(test)
            rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([20261129,case,h])))
            draws=np.stack([rng.choice(n,min(n,24),replace=False) for _ in range(2048)]).astype(np.int32)
            np.savez_compressed(ROOT/name,ids=test,pred=q['pred'],cell=cell,full=full[cell],
                                margin=simple[cell%4],draws=draws,base=q['base'])
    return (clock()-start).tolist()


if __name__ == '__main__':
    ROOT.mkdir(exist_ok=True)
    (ROOT/'prepare.lock').touch(exist_ok=False)
    pins=read(OLD)
    assert sha(RAW)==pins['inputs']['raw'] and sha(IDS)==pins['inputs']['ids']
    raw=np.load(RAW,mmap_mode='r')
    jedan.init()
    times=[]
    with np.load(IDS) as manifest:
        ids,users=manifest['ids'],manifest['users']
        assert len(set(ids))==len(ids)==6900 and set(users)==set(range(1,7))
        for h in range(1,7):
            keep=~np.isin(users,[h,h%6+1])
            times.append(prepare(h,raw,ids,users,dict(zip(ids[keep],manifest['labels'][keep])),pins))
            print('Frozen source and four queues for person',h,flush=True)
    files=sorted(ROOT.glob('*.npz'))
    write(ROOT/'FREEZE.json',dict(members={p.name:sha(p) for p in files},wall_cpu=times,
          inputs=pins['inputs'],parent=sha(OLD),
          code={n:sha(HERE/n) for n in ('estimator.py','freeze.py','PROTOCOL.md')}))
    with tarfile.open(ARCHIVE,'x:gz') as tar:
        for p in files+[ROOT/'FREEZE.json']:
            tar.add(p,arcname=p.name)
