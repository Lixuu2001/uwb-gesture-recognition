import hashlib
import itertools
import resource
import sys
import time
from pathlib import Path

import numpy as np
from radius import decisions

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"cloud_20261129_support_quality"))
import campaign as prior
from enrollment import inspect_bank,prototype

OUT=Path("/workspace/uwb-registration-radius")
FROZEN=prior.read(prior.RESULTS/"cloud_20261129_support_quality/FREEZE.json")


def select(ids, owners, labels, classes):
    digest={int(i):hashlib.sha256(f"radius-source-v1/{i}".encode()).digest() for i in ids}
    selections=[]
    for k in classes:
        candidates=np.flatnonzero(labels==k).tolist()
        counts=dict.fromkeys(np.unique(owners),0)
        selected=[]
        for _ in range(5):
            idx=min(candidates,key=lambda j:(counts[owners[j]],digest[ids[j]]))
            selected.append(ids[idx])
            counts[owners[idx]]+=1
            candidates.remove(idx)
        selections.append(selected)
    return np.array(selections)


def estimate(feat,floor):
    ratios=[]
    for triple in itertools.combinations(range(5),3):
        examples=feat[list(triple)]
        drop=inspect_bank(examples)[0]
        for x,j in zip(examples,drop):
            full=prototype(x,floor)[1].mean()
            cut=prototype(x[np.arange(5)!=j],floor)[1].mean()
            ratios.append(cut/full)
    return np.array(ratios), min(1.,float(np.mean(ratios)))


def run(case,h,raw,meta,pilot=False):
    t,c=time.monotonic(),time.process_time()
    name=f"case{case}_held{h}"
    path=prior.OUT/(name+".npz")
    assert prior.sha(path)==FROZEN["files"][path.name]
    routing=prior.TRAINED/name/"routing.npz"
    assert prior.sha(routing)==prior.BANK_PINS[name+"/routing.npz"]
    with np.load(path) as f,np.load(routing) as b:
        ids,owners=meta["ids"],meta["users"]
        source=np.isin(ids,b["train"])
        assert set(ids[source])==set(b["train"]) and set(owners[source]).isdisjoint({h,h%6+1})
        calibration=select(ids[source],owners[source],meta["labels"][source],f["base"][f["base"]!=11])
        assert calibration.shape==(5,5) and len(np.unique(calibration))==25
        encode=prior.encoder(name,raw)
        feat=encode(calibration.ravel()).reshape(5,5,3,-1)
        ratios,scale=estimate(feat,float(f["floor"]))
        if pilot:
            query_ids=b["train"][:96]; native=np.full(96,-1)
        else:
            query_ids=ids[owners==h]
            np.testing.assert_equal(query_ids,f["ids"])
            native=f["native"]
        query=encode(query_ids)
        centers,spreads=f["center"][:,:,:2],f["spread"][:,:,:2]
        actions,names=[],[]
        for r,regs in enumerate(f["registered"]):
            for scenario in range(4):
                a,n=decisions(query,native,regs,centers[r,scenario],spreads[r,scenario],scale,float(f["q"]))
                if not pilot:
                    np.testing.assert_array_equal(a[[0,3]],f["action"][r,scenario,[0,1]])
                actions.append(a);names.append(n)
        np.savez_compressed(OUT/("pilot.npz" if pilot else path.name),ids=query_ids,native=native,
                            base=f["base"],registered=f["registered"],support=f["support_ids"],
                            q=f["q"],scale=scale,ratios=ratios,source_ids=calibration,
                            action=np.array(actions).reshape(2,4,6,-1),names=np.array(names).reshape(2,4,6,-1))
    return dict(n=len(query_ids),cpu_s=time.process_time()-c,wall_s=time.monotonic()-t)


def main():
    stage=sys.argv[1]; assert stage in ("pilot","produce")
    OUT.mkdir(mode=0o700,exist_ok=True)
    assert not (OUT/"FREEZE.json").exists()
    resource.setrlimit(resource.RLIMIT_CPU,(720,720))
    prior.jedan.init()
    for key,p in [("raw",prior.RAW),("ids",prior.IDS)]:
        assert prior.sha(p)==FROZEN["pins"][key]
    raw=np.load(prior.RAW,mmap_mode="r")
    with np.load(prior.IDS) as m:
        assert len(set(m["ids"]))==len(m["ids"])==6900 and set(m["users"])==set(range(1,7))
        if stage=="pilot":
            prior.write(OUT/"pilot.json",run(2,1,raw,m,True))
        else:
            assert prior.read(OUT/"pilot.json")["n"]==96
            prior.write(OUT/"production.json",{f"{k}/{h}":run(k,h,raw,m) for k in range(2,5) for h in range(1,7)})


if __name__=="__main__":
    main()
