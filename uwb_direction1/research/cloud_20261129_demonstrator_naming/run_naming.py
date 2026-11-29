import resource
import sys
import time
from pathlib import Path
import numpy as np
from naming import ARMS,names

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"cloud_20261129_support_quality"))
import campaign as prior

OUT=Path("/workspace/uwb-demonstrator-naming")
PINS=prior.read(prior.RESULTS/"cloud_20261129_support_quality/FREEZE.json")


def run(case,h,raw,meta,pilot=False):
    t,c=time.monotonic(),time.process_time()
    stem=f"case{case}_held{h}"
    path=prior.OUT/(stem+".npz")
    assert prior.sha(path)==PINS["files"][path.name]
    with np.load(path) as f:
        ids,people=meta["ids"],meta["users"]
        source=~np.isin(people,[h,h%6+1])
        source_owner=dict(zip(ids[source],people[source]))
        groups=f["support_ids"]
        unique=np.unique(groups)
        owners=np.asarray([source_owner[i] for i in groups.ravel()]).reshape(groups.shape)
        encode=prior.encoder(stem,raw)
        if pilot:
            rows=ids[source & ~np.isin(ids,unique)][:96]
            native=np.full(len(rows),-1)
            ordinary=np.zeros((2,4,len(rows)),dtype=np.int8)
            use=np.ones(len(rows),bool)
        else:
            rows=f["ids"];np.testing.assert_array_equal(rows,ids[people==h])
            native=f["native"]
            ordinary=f["action"][:,:,0]
            use=(native<0)&np.any(ordinary>=0,axis=(0,1))
        features=encode(np.r_[unique,rows[use]])
        exemplars,query=np.split(features,[len(unique)])
        decisions=np.repeat(ordinary[:,:,None,:],len(ARMS),axis=2)
        common=np.empty((2,4,3),int)
        center=f["center"][:,:,0]; spread=f["spread"][:,:,0];regs=f["registered"]
        for r,classes in enumerate(regs):
            for g in range(4):
                admitted=(native<0)&(ordinary[r,g]>=0)
                take=admitted[use]
                obs=groups[r,g]
                bank=exemplars[np.searchsorted(unique,obs)]
                q=query[take]
                ds=np.column_stack([np.linalg.norm(q-p,axis=2).mean(1)/(s.mean()+1e-6)
                                    for p,s in zip(center[r,g],spread[r,g])])
                original=classes[ds.argmin(1)]
                if pilot:
                    decisions[r,g,0,admitted]=original
                else:
                    np.testing.assert_array_equal(original,ordinary[r,g,admitted])
                    assert np.all(ds.min(1)<=float(f["q"])+2e-5)
                result,common[r,g]=names(q,bank,obs,owners[r,g],classes)
                decisions[r,g,1:][:,admitted]=result
                for action in decisions[r,g]:
                    np.testing.assert_array_equal(action>=0,decisions[r,g,0]>=0)
                    np.testing.assert_array_equal(action[~admitted],decisions[r,g,0,~admitted])
        out="pilot" if pilot else stem
        np.savez_compressed(OUT/(out+".npz"),ids=rows,base=f["base"],registered=regs,
                    native=native,action=decisions,support=groups,owners=owners,common=common)
    return dict(n=len(rows),encoded_queries=int(use.sum()),wall_s=time.monotonic()-t,cpu_s=time.process_time()-c)


def main():
    stage=sys.argv[1];assert stage in ("pilot","produce")
    OUT.mkdir(mode=0o700,exist_ok=True)
    assert not (OUT/"FREEZE.json").exists()
    resource.setrlimit(resource.RLIMIT_CPU,(720,720))
    for p,k in [(prior.RAW,"raw"),(prior.IDS,"ids")]:
        assert prior.sha(p)==PINS["pins"][k]
    prior.jedan.init()
    raw=np.load(prior.RAW,mmap_mode="r")
    with np.load(prior.IDS) as m:
        assert len(set(m["ids"]))==len(m["ids"])==6900 and set(m["users"])==set(range(1,7))
        if stage=="pilot":
            prior.write(OUT/"pilot.json",run(2,1,raw,m,True))
        else:
            assert prior.read(OUT/"pilot.json")["n"]==96
            prior.write(OUT/"production.json",{f"{k}/{h}":run(k,h,raw,m) for k in range(2,5) for h in range(1,7)})


if __name__=="__main__":main()
