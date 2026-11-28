"""Disjoint repeated recordings for a source-only confirmation feasibility check."""
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cloud_20261128_early_open'))
from prefix_worker import Host,IDS,RAW,clock,read,sha,previous,jedan,write


def run():
    start=clock()
    expected=read(previous.PROJECT/'results/cloud_20261128_registration_transport/PILOT.json')['inputs']
    assert sha(IDS)==expected['ids']
    with np.load(IDS) as f:
        rows=np.flatnonzero(f['users']==3)
        ids=f['ids'][rows]
        y=f['labels'][rows]
    groups=[ids[y==k][:8] for k in range(12)]
    assert all(len(g)==8 for g in groups)
    pairs=np.stack(groups).reshape(-1,2)
    assert len(set(pairs.ravel()))==96
    host=Host(1)
    x=np.load(RAW,mmap_mode='r')[pairs.ravel()]
    z,m=host.checkpoint(x)
    pred=np.where(m>=0,host.base[z.argmax(1)],-1).reshape(-1,2)
    pred[pred==11]=-1
    requested=pred[:,0]>=0
    confirmed=requested&(pred[:,0]==pred[:,1])
    return dict(source_person=3,held_model=1,case=2,pairs=pairs.tolist(),predictions=pred.tolist(),
                samples=len(x),disjoint_pairs=len(pairs),requests=int(requested.sum()),
                same_command=int(confirmed.sum()),wall_cpu=(clock()-start).tolist())


if __name__=='__main__':
    dest=Path('/workspace/uwb-repeat-confirm')
    dest.mkdir(exist_ok=True)
    (dest/'source.lock').touch(exist_ok=False)
    jedan.init()
    write(dest/'source.json',run())
