import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
from enrollment import ARMS, hashed, make_banks, route

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"cloud_20261128_command_review"))
from review import HOST, TRAINED, IDS, RAW, previous, jedan, read, sha, write

OUT = Path("/workspace/uwb-support-quality")
RESULTS = previous.PROJECT/"results"
PINS = read(RESULTS/"cloud_20261129_query_search/FREEZE.json")["pins"]
BANK_PINS = read(RESULTS/"cloud_20261128_registration_transport/AUDIT.json")["members"]


def encoder(name, raw):
    cfg = previous.config()
    p = HOST/name/"host.pt"
    previous.bound(p,name+"/host.pt","cloud_20261128_inspector_transport")
    net = previous.MultiViewOSRNet(cfg,6)
    net.load_state_dict(torch.load(p,weights_only=True,map_location="cpu")["model"])
    def encode(ids):
        return previous.extract(net,previous.dataset(raw,ids),cfg,"cpu")[0].numpy()
    return encode


def enrollment_ids(case,h,registered,support,src,owners,labels):
    banks = np.repeat(support.reshape(2,1,3,5),4,axis=1)
    bad = np.full((2,4,3),-1,int)
    donor_class = np.full((2,4),-1,int)
    owner = dict(zip(src.tolist(),owners.tolist()))
    truth = dict(zip(src.tolist(),labels.tolist()))
    assert all(truth[i]==k for k,group in zip(registered.ravel(),support) for i in group)
    for role in range(2):
        for k,group in enumerate(banks[role,0]):
            prefix = f"{case}/{h}/{role}/{k}/"
            possible = np.isin(labels,np.delete(registered[role],k)) & ~np.isin(src,support)
            for j in sorted(range(5),key=lambda j:hashed("slot/"+prefix+str(group[j]))):
                pool = src[possible & (owners==owner[int(group[j])])]
                if len(pool):
                    replacement = min(pool,key=lambda i:hashed("donor/"+prefix+str(i)))
                    banks[role,k+1,k,j] = replacement
                    bad[role,k+1,k] = j
                    donor_class[role,k+1] = truth[replacement]
                    break
            assert bad[role,k+1,k]>=0
    return banks,bad,donor_class


def run(case,h,raw,meta,pilot=False):
    t,c = time.monotonic(),time.process_time()
    name=f"case{case}_held{h}"
    p=TRAINED/name/"routing.npz"
    assert sha(p)==BANK_PINS[name+"/routing.npz"]
    ids, users = meta["ids"],meta["users"]
    src = ~np.isin(users,[h,h%6+1])
    with np.load(p) as b:
        classes=b["novel"]
        banks,bad,donor=enrollment_ids(case,h,classes,b["support"],ids[src],users[src],meta["labels"][src])
        unique=np.unique(banks)
        assert set(unique)<=set(ids[src]) and set(b["train"])<=set(ids[src])
        assert set(b["validation"])<=set(ids[users==h%6+1])
        encode=encoder(name,raw)
        support=encode(unique)
        floor=float(b["spreads"][:6].mean())
        q=float(b["q"])
        if pilot:
            query_ids=b["train"][:96]
            query=encode(query_ids)
            native=np.full(len(query),-1)
        else:
            query_ids=ids[users==h]
            np.testing.assert_array_equal(query_ids,b["test"])
            query=encode(query_ids)
            native=b["decisions"][0,:,0]
        arrays={k:[] for k in ["center","spread","remove","scores","action"]}
        for role in range(2):
            for scenario in range(4):
                observed=banks[role,scenario]
                feat=support[np.searchsorted(unique,observed)]
                center,spread,remove,score=make_banks(feat,observed,floor,bad[role,scenario])
                action=np.stack([route(query,native,classes[role],p,s,q) for p,s in zip(center,spread)])
                if scenario==0:
                    np.testing.assert_allclose(center[0],b["centers"][6+3*role:9+3*role],atol=1e-5,rtol=1e-5)
                    if not pilot:
                        np.testing.assert_array_equal(action[0],b["decisions"][role,:,2])
                for key,v in zip(arrays,(center,spread,remove,score,action.astype('i1'))):
                    arrays[key].append(v)
        outputs={k:np.stack(v).reshape(2,4,*v[0].shape) for k,v in arrays.items()}
        outputs.update(ids=query_ids,base=b["classes"],registered=classes,native=native,q=q,
                       support_ids=banks,injected=bad,donor_class=donor, floor=floor, source_ids=unique)
        assert np.isfinite(outputs["center"]).all() and np.isfinite(outputs["spread"]).all()
        outname="pilot" if pilot else name
        np.savez_compressed(OUT/(outname+".npz"),**outputs)
    return dict(n=len(query_ids), wall_s=time.monotonic()-t,cpu_s=time.process_time()-c)


def main():
    stage=sys.argv[1]
    assert stage in ("pilot","produce")
    OUT.mkdir(mode=0o700,exist_ok=True)
    assert not (OUT/"FREEZE.json").exists()
    resource.setrlimit(resource.RLIMIT_CPU,(720,720))
    assert sha(IDS)==PINS["ids"] and sha(RAW)==PINS["raw"]
    jedan.init()
    raw=np.load(RAW,mmap_mode="r")
    with np.load(IDS) as meta:
        assert len(set(meta["ids"]))==len(meta["ids"])==6900 and set(meta["users"])==set(range(1,7))
        if stage=="pilot":
            write(OUT/"pilot.json",run(2,1,raw,meta,True))
        else:
            assert read(OUT/"pilot.json")["n"]==96
            result={f"{case}/{h}":run(case,h,raw,meta) for case in range(2,5) for h in range(1,7)}
            write(OUT/"production.json",result)


if __name__=="__main__":
    main()
