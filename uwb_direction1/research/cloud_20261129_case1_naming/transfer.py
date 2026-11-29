"""Post-admission case-1 gesture naming, crossing distance summary and class scale."""
import resource
import sys
import time
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"cloud_20261128_registration_route"))
import route as host

STUDY=host.PROJECT/"results/cloud_20261128_registration_route"
PINS=host.read(STUDY/"pilot.json")["input_sha"]
OUT=Path("/workspace/uwb-case1-exemplar-naming")
ARMS=("center_scaled","center_raw","pooled_scaled","pooled_raw")


def naming_distances(query,support,centers,spreads):
    center=np.column_stack([np.linalg.norm(query-p,axis=-1).mean(1) for p in centers])
    per_example=np.stack([np.linalg.norm(query[:,None]-x,axis=-1).mean(-1) for x in support],axis=1)
    pooled=per_example.astype(float).mean(axis=2)
    scale=spreads.mean(axis=1)+1e-6
    return np.stack([center/scale,center,pooled/scale,pooled])


def encode(h,raw,rows):
    cfg,net=host.model_for(h)
    return host.extract(net,host.dataset(raw,rows),cfg,"cpu")[0].numpy()


def run(h,raw,ids,users,pilot):
    t,c=time.monotonic(),time.process_time()
    name=f"held{h}.npz"
    path=host.ROOT/name
    host.bound(path,name,"cloud_20261128_registration_route")
    with np.load(path) as bank:
        src=~np.isin(users,[h,h%6+1])
        shots=bank["support"].reshape(2,3,5)
        assert len(np.unique(shots))==30 and set(shots.ravel())<=set(ids[src])
        assert set(bank["train"])<=set(ids[src]) and set(bank["validation"])<=set(ids[users==h%6+1])
        q=float(bank["q"])
        if pilot:
            rows=bank["train"][:96]
            native=np.full(len(rows),-1)
            ordinary=np.full((2,len(rows)),-1)
            union=np.ones(len(rows),bool)
        else:
            rows=bank["test"];np.testing.assert_array_equal(rows,ids[users==h])
            native=bank["base"];ordinary=bank["decisions"][:,:,2]
            union=(native<0)&np.any(ordinary>=0,axis=0)
        feat=encode(h,raw,np.r_[shots.ravel(),rows[union]])
        supports=feat[:30].reshape(2,3,5,3,-1);query=feat[30:]
        spreads=bank["spreads"][6:].reshape(2,3,3)
        centers=bank["centers"][6:].reshape(2,3,3,-1)
        np.testing.assert_allclose(supports.mean(axis=2),centers,rtol=2e-5,atol=2e-5)
        action=np.repeat(ordinary[:,None,:],4,axis=1)
        distances=[]
        for role,regs in enumerate(host.NEW):
            ds=naming_distances(query,supports[role],centers[role],spreads[role])
            distances.append(ds)
            take=ds[0].min(1)<=q
            winners=regs[ds.argmin(axis=2)]
            if pilot:
                action[role][:,take]=winners[:,take]
            else:
                expected=bank["dist"][union,6+role*3:9+role*3]
                np.testing.assert_allclose(ds[0],expected,rtol=3e-5,atol=3e-5)
                allowed=(native<0)&(ordinary[role]>=0)
                np.testing.assert_array_equal(take,allowed[union])
                np.testing.assert_array_equal(winners[0,take],ordinary[role,allowed])
                action[role][:,allowed]=winners[:,take]
                assert np.all((action[role]>=0)==(ordinary[role]>=0))
                np.testing.assert_array_equal(action[role][:,~allowed],np.repeat(ordinary[role,None,~allowed].reshape(1,-1),4,axis=0))
        np.savez_compressed(OUT/("pilot.npz" if pilot else name),ids=rows,encoded=rows[union],native=native,
                            action=action.astype("i1"),distances=np.stack(distances),support=shots,q=q,
                            base=host.BASE,registered=host.NEW)
    return dict(n=len(rows),encoded=int(union.sum()),cpu_s=time.process_time()-c,wall_s=time.monotonic()-t)


def main():
    stage=sys.argv[1];assert stage in ("pilot","produce")
    OUT.mkdir(mode=0o700,exist_ok=True)
    assert not (OUT/"FREEZE.json").exists()
    resource.setrlimit(resource.RLIMIT_CPU,(480,480))
    for p,k in [(host.RAW,"raw"),(host.IDS,"ids")]:assert host.sha(p)==PINS[k]
    raw=np.load(host.RAW,mmap_mode="r")
    with np.load(host.IDS) as m: ids,users=m["ids"],m["users"]
    assert len(np.unique(ids))==len(ids)==6900 and set(users)==set(range(1,7))
    if stage=="pilot":host.write(OUT/"pilot.json",run(1,raw,ids,users,True))
    else:
        assert host.read(OUT/"pilot.json")["n"]==96
        host.write(OUT/"production.json",{str(h):run(h,raw,ids,users,False) for h in range(1,7)})


if __name__=="__main__":main()
